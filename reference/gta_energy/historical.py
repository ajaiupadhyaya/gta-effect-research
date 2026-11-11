"""Run retrospective LightGBM forecasts and descriptive November/October placebos."""

import argparse
import csv
import json
import math
import platform
import statistics
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np

from gta_energy.pilot import (
    BASELINES, HOUR, WEEK, hours, launch_hours, metric_rows, parse_utc, read_load,
    sha256, write_csv,
)

DAY = 24 * HOUR
ORIGIN_LEAD = 2 * HOUR
LOAD_DELAY = 2 * HOUR
LAGS = (4, 5, 6, 8, 12, 24, 48, 168, 336, 504, 672)
MODELS = (*BASELINES, "ridge", "lightgbm")
SEED = 20261110
BOOTSTRAP_DRAWS = 9999
EVAL_START = parse_utc("2025-01-01T00:00:00Z")
EVAL_STOP = parse_utc("2026-01-01T00:00:00Z")


def load_archives(directory, authorities, cutoff, provenance_path):
    with provenance_path.open(newline="") as stream:
        extracts = list(csv.DictReader(stream))
    loads = {ba: {} for ba in authorities}
    # If overlapping extracts disagree, exclude the timestamp from every analysis.
    conflicts = {ba: set() for ba in authorities}
    per_file = {}
    identical_overlaps = defaultdict(int)
    for extract in extracts:
        filename = extract["filename"]
        path = directory / filename
        if not path.is_file():
            raise ValueError(f"Missing historical input: {path}")
        if sha256(path) != extract["sha256"]:
            raise ValueError(f"Historical input checksum mismatch: {path}")
        observed, diagnostics = read_load(path, authorities, cutoff)
        per_file[filename] = diagnostics
        for ba in authorities:
            merged = loads[ba]
            for end, value in observed[ba].items():
                if end in conflicts[ba]:
                    continue
                if end not in merged:
                    merged[end] = value
                elif merged[end] == value:
                    identical_overlaps[ba] += 1
                else:
                    conflicts[ba].add(end)
                    del merged[end]
    summary = {}
    for ba, load in loads.items():
        first, last = min(load), max(load)
        summary[ba] = {
            "first_valid_hour_end_utc": first.isoformat(),
            "last_valid_hour_end_utc": last.isoformat(),
            "valid_hours": len(load),
            "unusable_hours_within_valid_range": int((last - first) / HOUR) + 1 - len(load),
            "identical_archive_overlaps": identical_overlaps[ba],
            "conflicting_archive_overlaps": len(conflicts[ba]),
        }
    return loads, {"summary": summary, "by_extract": per_file}


def lag_features(load, target):
    latest_available = target - ORIGIN_LEAD - LOAD_DELAY
    return tuple(
        load.get(end, math.nan) if end <= latest_available else math.nan
        for end in (target - lag * HOUR for lag in LAGS)
    )


def feature_row(load, target, zone):
    lags = lag_features(load, target)
    start = (target - HOUR).astimezone(zone)
    return (*lags, start.hour, start.weekday(), start.month, start.timetuple().tm_yday,
            start.utcoffset() / HOUR)


def train_ends(fold_start, days=180):
    # The first evaluation forecast fixes the model fit cutoff for the fold.
    latest_label = fold_start - ORIGIN_LEAD - LOAD_DELAY
    return hours(fold_start - days * DAY, latest_label + HOUR)


def placebo_dates(year):
    for month in (10, 11):
        # Veterans Day is the only federal holiday that can fall among the first
        # three Thursdays of these months, including Friday observance on Thursday.
        veterans = date(year, 11, 11)
        observed = {veterans}
        if veterans.weekday() == 5:
            observed.add(veterans - timedelta(days=1))
        if veterans.weekday() == 6:
            observed.add(veterans + timedelta(days=1))
        candidates = [date(year, month, day) for day in range(1, 29)]
        yield from [day for day in candidates if day.weekday() == 3 and day not in observed][:3]


def fold_ranges():
    for year in range(2022, 2026):
        months = range(1, 13) if year == 2025 else (10, 11)
        for month in months:
            start = EVAL_START.replace(year=year, month=month)
            stop = start.replace(month=month + 1) if month < 12 else EVAL_STOP
            yield start, stop


def linear_design(values):
    lags = values[:, :len(LAGS)]
    hour, weekday, month, day_of_year, utc_offset = values[:, len(LAGS):].T
    hour_of_week = weekday.astype(int) * 24 + hour.astype(int)
    angle = 2 * np.pi * day_of_year / 365.25
    return np.column_stack((
        lags, np.eye(168)[hour_of_week], np.eye(12)[month.astype(int) - 1],
        np.sin(angle), np.cos(angle), utc_offset,
    ))


def ridge_predict(train, labels, test):
    train_design, test_design = linear_design(train), linear_design(test)
    fills = np.nanmedian(train_design, axis=0)
    train_design = np.where(np.isnan(train_design), fills, train_design)
    test_design = np.where(np.isnan(test_design), fills, test_design)
    center, spread = train_design.mean(axis=0), train_design.std(axis=0)
    spread[spread == 0] = 1
    train_standard = (train_design - center) / spread
    test_standard = (test_design - center) / spread
    centered_labels = labels - labels.mean()
    penalty = 10 * np.eye(train_standard.shape[1])
    coefficients = np.linalg.solve(
        train_standard.T @ train_standard + penalty, train_standard.T @ centered_labels
    )
    return test_standard @ coefficients + labels.mean()


def run_authority(ba, load, zone):
    errors = defaultdict(list)
    predictions = {}
    fold_audit = []
    for start, stop in fold_ranges():
        train = [target for target in train_ends(start) if target in load]
        scale = statistics.mean(
            abs(load[target] - load[target - WEEK])
            for target in train if target - WEEK in load
        )
        rows = []
        test = []
        seasonal = []
        for target in hours(start, stop):
            if target not in load:
                continue
            features = feature_row(load, target, zone)
            daily = features[LAGS.index(24)]
            weekly, *older = features[LAGS.index(168):len(LAGS)]
            if not all(math.isfinite(value) for value in (daily, weekly, *older)):
                continue
            rows.append(features)
            test.append(target)
            seasonal.append((daily, weekly, statistics.median((weekly, *older))))

        train_features = np.asarray([feature_row(load, t, zone) for t in train])
        train_labels = np.asarray([load[t] for t in train])
        test_features = np.asarray(rows)
        ridge = ridge_predict(train_features, train_labels, test_features)
        estimator = lgb.train(
            {
                "objective": "regression_l1", "learning_rate": 0.07,
                "num_leaves": 31, "min_data_in_leaf": 40, "num_threads": 2,
                "seed": SEED, "verbosity": -1, "deterministic": True, "force_col_wise": True,
            },
            lgb.Dataset(train_features, label=train_labels),
            num_boost_round=120,
        )
        estimates = estimator.predict(test_features, num_threads=2)
        for target, seasonal_values, linear, boosted in zip(test, seasonal, ridge, estimates, strict=True):
            actual = load[target]
            forecast = (*seasonal_values, float(linear), float(boosted))
            predictions[target] = (actual, forecast, scale)
            if start < EVAL_START:
                continue
            local = (target - HOUR).astimezone(zone)
            season = ("DJF", "MAM", "JJA", "SON")[(local.month % 12) // 3]
            hour_group = "weekday_07_22" if local.weekday() < 5 and 7 <= local.hour < 23 else "other_hours"
            for model, predicted in zip(MODELS, forecast, strict=True):
                for segment in ("all", season, hour_group):
                    errors[ba, model, segment].append((actual - predicted, scale))

        fold_audit.append({
            "ba": ba, "fold_start_utc": start.isoformat(), "fold_end_utc": stop.isoformat(),
            "first_training_label_end_utc": train[0].isoformat(),
            "last_training_label_end_utc": train[-1].isoformat(),
            "training_hours": len(train), "evaluation_hours": len(test),
            "possible_evaluation_hours": int((stop - start) / HOUR),
        })
    return list(metric_rows(errors)), predictions, fold_audit


def paired_intervals(predictions, challenger, reference):
    rng = np.random.default_rng(SEED)
    weeks = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0]))
    challenger_index, reference_index = MODELS.index(challenger), MODELS.index(reference)
    for ba, values in predictions.items():
        for target, (actual, forecast, scale) in values.items():
            if not EVAL_START <= target < EVAL_STOP:
                continue
            day = target.date()
            monday = day - timedelta(days=day.weekday())
            base_error = abs(actual - forecast[reference_index])
            diff = abs(actual - forecast[challenger_index]) - base_error
            for group, value in ((ba, diff), ("all_authorities_scaled", diff / scale)):
                bucket = weeks[monday][group]
                bucket[0] += value
                bucket[1] += base_error if group == ba else base_error / scale
                bucket[2] += 1
    draws = rng.integers(0, len(weeks), size=(BOOTSTRAP_DRAWS, len(weeks)))
    for group in (*predictions, "all_authorities_scaled"):
        totals = np.asarray([row[group] for _, row in sorted(weeks.items())])
        bootstrap = totals[draws].sum(axis=1)
        replicates = bootstrap[:, 0] / bootstrap[:, 2]
        lower, upper = np.quantile(replicates, [0.025, 0.975])
        difference, base, count = totals.sum(axis=0)
        yield {
            "group": group,
            "metric": "MASE" if group == "all_authorities_scaled" else "MAE_MW",
            "paired_hours": int(count), "utc_calendar_weeks": len(weeks),
            "challenger": challenger, "reference": reference,
            "challenger_minus_reference": difference / count,
            "lower_95": lower, "upper_95": upper,
            "relative_change_percent": 100 * difference / base,
        }


def descriptive_placebos(predictions, authorities):
    for year in range(2022, 2026):
        for day in placebo_dates(year):
            for ba, zone in authorities.items():
                ends = list(launch_hours(day, ZoneInfo(zone)))
                scored = [predictions[ba][end] for end in ends if end in predictions[ba]]
                for model in ("prior_day", "ridge", "lightgbm"):
                    index = MODELS.index(model)
                    complete = len(scored) == len(ends)
                    errors = [actual - forecast[index] for actual, forecast, _ in scored]
                    yield {
                        "date_local": day.isoformat(), "ba": ba, "model": MODELS[index],
                        "first_hour_start_utc": (ends[0] - HOUR).isoformat(), "hours": len(scored),
                        "mean_residual_mw": statistics.mean(errors) if complete else None,
                        "percent_of_forecast": (
                            100 * sum(errors) / sum(forecast[index] for _, forecast, _ in scored)
                            if complete else None
                        ),
                    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/historical"))
    args = parser.parse_args()
    study_path = Path("configs/study.json")
    prereg = json.loads(Path("manifests/run_manifest.json").read_text())
    if sha256(study_path) != prereg["study_config_sha256"]:
        parser.error("Study configuration hash does not match the preregistration manifest")
    if sha256(Path(prereg["preregistration"]["path"])) != prereg["preregistration"]["sha256"]:
        parser.error("Preregistration hash does not match the manifest")
    study = json.loads(study_path.read_text())
    authorities = study["pilot"]["balancing_authorities"]
    provenance = Path("manifests/historical_load_provenance.csv")
    try:
        loads, validation = load_archives(
            args.archive_dir, authorities, parse_utc(study["historical_data_before_utc"]), provenance,
        )
    except ValueError as error:
        parser.error(str(error))
    metrics = []
    predictions = {}
    folds = []
    for ba, zone in authorities.items():
        scores, predictions[ba], audit = run_authority(ba, loads[ba], ZoneInfo(zone))
        metrics.extend(scores)
        folds.extend(audit)
        print(f"{ba}: completed {len(audit)} monthly folds", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "forecast_metrics.csv", metrics)
    comparisons = [
        row
        for challenger, reference in (("lightgbm", "prior_day"), ("ridge", "prior_day"),
                                      ("lightgbm", "ridge"))
        for row in paired_intervals(predictions, challenger, reference)
    ]
    write_csv(args.output / "paired_intervals.csv", comparisons)
    write_csv(args.output / "placebos.csv", list(descriptive_placebos(predictions, authorities)))
    write_csv(args.output / "fold_audit.csv", folds)
    metadata = {
        "archive_provenance_sha256": sha256(provenance),
        "analysis_code_sha256": sha256(Path(__file__)),
        "preregistration_sha256": prereg["preregistration"]["sha256"],
        "python": platform.python_version(), "hardware": platform.machine(),
        "numpy": np.__version__, "lightgbm": lgb.__version__,
        "seed": SEED, "bootstrap_draws": BOOTSTRAP_DRAWS,
        "issue_lead_hours_before_target_end": ORIGIN_LEAD / HOUR,
        "assumed_load_publication_delay_hours": LOAD_DELAY / HOUR,
        "validation": validation,
    }
    (args.output / "run_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
