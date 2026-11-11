"""Evaluate previous-day NYISO temperature forecasts on EIA NYIS load."""

import argparse
import json
import math
import statistics
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np

from gta_energy.historical import EVAL_START, ORIGIN_LEAD, WEEK, feature_row, fold_ranges, linear_design, load_archives, train_ends
from gta_energy.model_comparison import fit_ridge, normalize
from gta_energy.nyiso import EASTERN, read_inputs
from gta_energy.pilot import HOUR, forecasts, hours, metric_rows, parse_utc, sha256, write_csv


def temperature_at_issue(day_weather, target):
    day = (target - HOUR).astimezone(EASTERN).date()
    issue = (target - ORIGIN_LEAD).astimezone(EASTERN)
    # The archive selection enforces a prior-day morning timestamp.
    if issue.date() < day - timedelta(days=1):
        return [math.nan] * 4
    low, high = day_weather.get(day, (math.nan, math.nan))
    return low, high, max(35 - low, 0), max(high - 75, 0)


def run(load, daily_weather):
    errors = defaultdict(list)
    weekly = defaultdict(lambda: np.zeros(3))
    for start, stop in fold_ranges():
        if start < EVAL_START:
            continue
        train = [t for t in train_ends(start) if t in load]
        test = [t for t in hours(start, stop)
                if t in load and forecasts(load, t) is not None
                and np.isfinite(temperature_at_issue(daily_weather, t)).all()]
        labels = np.asarray([load[t] for t in train])
        actual = np.asarray([load[t] for t in test])
        scale = statistics.mean(abs(load[t] - load[t - WEEK]) for t in train if t - WEEK in load)
        train_design = linear_design(np.asarray([feature_row(load, t, EASTERN) for t in train]))
        test_design = linear_design(np.asarray([feature_row(load, t, EASTERN) for t in test]))
        x_train, x_test = normalize(train_design, test_design)
        base = actual - fit_ridge(x_train, labels, x_test)
        x_train, x_test = normalize(
            np.column_stack((train_design, [temperature_at_issue(daily_weather, t) for t in train])),
            np.column_stack((test_design, [temperature_at_issue(daily_weather, t) for t in test])),
        )
        adjusted = actual - fit_ridge(x_train, labels, x_test)
        errors["NYIS", "ridge_load_only", "all"].extend((float(e), scale) for e in base)
        errors["NYIS", "ridge_weather", "all"].extend((float(e), scale) for e in adjusted)
        for t, e_base, e_weather in zip(test, base, adjusted, strict=True):
            week = t.date() - timedelta(days=t.weekday())
            weekly[week] += [abs(e_base) / scale, abs(e_weather) / scale, 1]
    blocks = np.asarray(list(weekly.values()))
    rng = np.random.default_rng(20261110)
    draws = rng.integers(0, len(blocks), size=(9999, len(blocks)))
    sums = blocks[draws].sum(axis=1)
    low, high = np.quantile((sums[:, 1] - sums[:, 0]) / sums[:, 2], [0.025, 0.975])
    base, weather, n = blocks.sum(axis=0)
    return list(metric_rows(errors)), {
        "paired_hours": int(n), "weeks": len(blocks),
        "weather_minus_load_only_mase": (weather - base) / n,
        "lower_95": low, "upper_95": high, "relative_change_percent": 100 * (weather - base) / base,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, required=True)
    parser.add_argument("--nyiso-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/weather"))
    args = parser.parse_args()
    eia_provenance = Path("manifests/historical_load_provenance.csv")
    nyiso_provenance = Path("manifests/nyiso_provenance.csv")
    loads, _ = load_archives(args.archive_dir, ["NYIS"], parse_utc("2026-11-10T00:00:00Z"),
                            eia_provenance)
    _, weather, _ = read_inputs(args.nyiso_dir, nyiso_provenance)
    metrics, effect = run(loads["NYIS"], weather)
    effect.update({"analysis_code_sha256": sha256(Path(__file__)),
                   "nyiso_provenance_sha256": sha256(nyiso_provenance),
                   "eia_provenance_sha256": sha256(eia_provenance)})
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "nyis_weather_scores.csv", metrics)
    (args.output / "nyis_weather_comparison.json").write_text(json.dumps(effect, indent=2) + "\n")


if __name__ == "__main__":
    main()
