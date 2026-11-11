"""Compare ridge and a CPU neural network with matched attention ablations."""

import argparse

import json
import math
import platform
import random
import statistics
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import nn

from gta_energy.attention import attention_asof, read_daily_views
from gta_energy.historical import (
    EVAL_START, ORIGIN_LEAD, SEED, WEEK, feature_row, fold_ranges,
    linear_design, load_archives, train_ends,
)
from gta_energy.pilot import forecasts, hours, metric_rows, parse_utc, sha256, write_csv

VARIANTS = ("load_only", "attention", "shuffled")
MODELS = tuple(f"{model}_{variant}" for model in ("ridge", "mlp") for variant in VARIANTS)
NEURAL_SEEDS = (SEED, SEED + 1)
EPOCHS = 24
BOOTSTRAP_DRAWS = 9999


def attention_features(views, target):
    day, real = attention_asof(views, target - ORIGIN_LEAD)
    week = day - timedelta(days=day.weekday())
    # Block shuffle from older weeks only. Every day in a donor week retains its weekday.
    donor_offset = random.Random(SEED + week.toordinal()).randint(1, 8)
    shuffled = views.get(day - timedelta(weeks=donor_offset))
    return [math.log1p(value) if value is not None else math.nan for value in (real, shuffled)]


def normalize(train, test):
    valid = np.isfinite(train).any(axis=0)
    train, test = train[:, valid], test[:, valid]
    fill = np.nanmedian(train, axis=0)
    train = np.where(np.isnan(train), fill, train)
    test = np.where(np.isnan(test), fill, test)
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    return (train - mean) / scale, (test - mean) / scale


def fit_ridge(train, labels, test):
    centered = labels - labels.mean()
    matrix = train.T @ train + 10 * np.eye(train.shape[1])
    return test @ np.linalg.solve(matrix, train.T @ centered) + labels.mean()


def fit_mlp(train, labels, test):
    center, spread = labels.mean(), labels.std()
    x_train = torch.tensor(train, dtype=torch.float32)
    y_train = torch.tensor((labels - center) / spread, dtype=torch.float32)
    x_test = torch.tensor(test, dtype=torch.float32)
    estimates = []
    for seed in NEURAL_SEEDS:
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(train.shape[1], 48), nn.ReLU(),
                              nn.Linear(48, 24), nn.ReLU(), nn.Linear(24, 1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
        for _ in range(EPOCHS):
            for batch in torch.randperm(len(labels)).split(256):
                optimizer.zero_grad()
                error = nn.functional.smooth_l1_loss(model(x_train[batch]).flatten(), y_train[batch])
                error.backward()
                optimizer.step()
        with torch.inference_mode():
            estimates.append(model(x_test).flatten().numpy() * spread + center)
    return np.mean(estimates, axis=0)


def paired_results(blocks):
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(blocks), size=(BOOTSTRAP_DRAWS, len(blocks)))
    contrasts = (
        ("mlp_load_only", "ridge_load_only"),
        ("ridge_attention", "ridge_load_only"), ("ridge_shuffled", "ridge_load_only"),
        ("mlp_attention", "mlp_load_only"), ("mlp_shuffled", "mlp_load_only"),
        ("ridge_attention", "ridge_shuffled"), ("mlp_attention", "mlp_shuffled"),
    )
    for challenger, reference in contrasts:
        rows = np.asarray([
            (block[challenger] - block[reference], block[reference], block["hours"])
            for _, block in sorted(blocks.items())
        ])
        sampled = rows[draws].sum(axis=1)
        low, high = np.quantile(sampled[:, 0] / sampled[:, 2], [0.025, 0.975])
        delta, baseline, count = rows.sum(axis=0)
        yield {
            "challenger": challenger, "reference": reference, "paired_hours": int(count),
            "difference_mase": delta / count, "lower_95": low, "upper_95": high,
            "relative_change_percent": 100 * delta / baseline,
        }


def run(loads, authorities, views):
    errors = defaultdict(list)
    blocks = defaultdict(lambda: defaultdict(float))
    for ba, zone_name in authorities.items():
        zone = ZoneInfo(zone_name)
        load = loads[ba]
        for start, stop in fold_ranges():
            if start < EVAL_START:
                continue
            train = [t for t in train_ends(start) if t in load]
            test = [t for t in hours(start, stop) if t in load and forecasts(load, t) is not None]
            labels = np.asarray([load[t] for t in train])
            actual = np.asarray([load[t] for t in test])
            scale = statistics.mean(abs(load[t] - load[t - WEEK]) for t in train if t - WEEK in load)
            train_design = linear_design(np.asarray([feature_row(load, t, zone) for t in train]))
            test_design = linear_design(np.asarray([feature_row(load, t, zone) for t in test]))
            train_attention = np.asarray([attention_features(views, t) for t in train])
            test_attention = np.asarray([attention_features(views, t) for t in test])
            weeks = [t.date() - timedelta(days=t.weekday()) for t in test]
            for week in weeks:
                blocks[week]["hours"] += 1
            for variant_idx, variant in enumerate(VARIANTS):
                x_train, x_test = train_design, test_design
                if variant != "load_only":
                    column = variant_idx - 1
                    x_train = np.column_stack((x_train, train_attention[:, column]))
                    x_test = np.column_stack((x_test, test_attention[:, column]))
                x_train, x_test = normalize(x_train, x_test)
                for model_name, fit in (("ridge", fit_ridge), ("mlp", fit_mlp)):
                    name = f"{model_name}_{variant}"
                    residuals = actual - fit(x_train, labels, x_test)
                    errors[ba, name, "all"].extend((float(error), scale) for error in residuals)
                    for week, error in zip(weeks, residuals, strict=True):
                        blocks[week][name] += abs(error) / scale
        print(f"{ba}: finished deep and attention comparisons", flush=True)
    return list(metric_rows(errors)), list(paired_results(blocks))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", required=True, type=Path)
    parser.add_argument("--attention", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/attention_models"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    study_path = Path("configs/study.json")
    prereg = json.loads(Path("manifests/run_manifest.json").read_text())
    if sha256(study_path) != prereg["study_config_sha256"]:
        parser.error("Study configuration hash does not match the preregistration manifest")
    if sha256(Path(prereg["preregistration"]["path"])) != prereg["preregistration"]["sha256"]:
        parser.error("Preregistration hash does not match the manifest")
    study = json.loads(study_path.read_text())
    authorities = study["pilot"]["balancing_authorities"]
    provenance = Path("manifests/historical_load_provenance.csv")
    views = read_daily_views(args.attention)
    loads, _ = load_archives(args.archive_dir, authorities,
                            parse_utc(study["historical_data_before_utc"]), provenance)
    metrics, contrasts = run(loads, authorities, views)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "model_metrics.csv", metrics)
    write_csv(args.output / "paired_intervals.csv", contrasts)
    summary = {
        "analysis_code_sha256": sha256(Path(__file__)),
        "preregistration_sha256": prereg["preregistration"]["sha256"],
        "archive_provenance_sha256": sha256(provenance),
        "attention_sha256": sha256(args.attention), "torch_version": torch.__version__,
        "numpy_version": np.__version__, "python": platform.python_version(),
        "hardware": platform.machine(), "device": "CPU", "gpu_hours": 0,
        "ensemble_seeds": NEURAL_SEEDS, "training_epochs": EPOCHS,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
    }
    (args.output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
