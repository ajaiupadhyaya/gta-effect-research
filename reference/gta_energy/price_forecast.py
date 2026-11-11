"""Test whether already-observed NYISO load surprises improve spread forecasts."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from gta_energy.model_comparison import fit_ridge, normalize
from gta_energy.nyiso import ZONE_IDS
from gta_energy.pilot import HOUR, sha256, write_csv

SEED = 20261110


def price_features(row, lookup):
    hour = datetime.fromisoformat(row["hour_start_utc"])
    zone = row["zone"]
    # Four hours between interval starts implies three hours since the lagged
    # interval ended. At one-hour lead, two publication hours have elapsed.
    surprises = [lookup.get((zone, hour - offset * HOUR)) for offset in (4, 24)]
    if any(value is None for value in surprises):
        return None
    local = datetime.fromisoformat(row["hour_start_local"])
    calendar = (
        *np.eye(11)[ZONE_IDS[zone] - 61752],
        *np.eye(168)[local.weekday() * 24 + local.hour],
        np.sin(2 * np.pi * local.month / 12), np.cos(2 * np.pi * local.month / 12),
    )
    market = [float(row[name]) for name in ("day_ahead_usd_mwh", "forecast_mw",
                                          "forecast_low_f", "forecast_high_f")]
    return hour, (*calendar, *market, *surprises), float(row["spread_usd_mwh"])


def run(panel):
    lookup = {(row["zone"], datetime.fromisoformat(row["hour_start_utc"])):
              float(row["surprise_mw"]) for row in panel}
    samples = sorted(
        (sample for row in panel if (sample := price_features(row, lookup)) is not None),
        key=lambda sample: sample[0],
    )
    timestamps = np.array([hour.timestamp() for hour, _, _ in samples])
    features = np.asarray([x for _, x, _ in samples])
    labels = np.asarray([y for _, _, y in samples])
    by_week = defaultdict(lambda: np.zeros(4))
    for month in range(7, 13):
        start = datetime(2025, month, 1, tzinfo=timezone.utc)
        stop = start.replace(month=month+1) if month < 12 else datetime(2026, 1, 1, tzinfo=timezone.utc)
        # The model is fit one hour before the first test interval and uses
        # training price labels with a two-hour lag from interval end.
        train = ((start - timedelta(days=120)).timestamp() <= timestamps) & (
            timestamps <= (start - 4 * HOUR).timestamp())
        test = (start.timestamp() <= timestamps) & (timestamps < stop.timestamp())
        actual = labels[test]
        x_train, x_test = normalize(features[train, :-2], features[test, :-2])
        baseline_error = abs(actual - fit_ridge(x_train, labels[train], x_test))
        x_train, x_test = normalize(features[train], features[test])
        surprise_error = abs(actual - fit_ridge(x_train, labels[train], x_test))
        for stamp, no_spread_error, base, enriched in zip(
            timestamps[test], abs(actual), baseline_error, surprise_error, strict=True
        ):
            day = datetime.fromtimestamp(stamp, timezone.utc).date()
            week = day - timedelta(days=day.weekday())
            by_week[week] += [no_spread_error, base, enriched, 1]
    blocks = np.asarray(list(by_week.values()))
    draws = np.random.default_rng(SEED).integers(0, len(blocks), size=(9999, len(blocks)))
    replicates = blocks[draws].sum(axis=1)
    reference, baseline, enriched, total = blocks.sum(axis=0)
    low, high = np.quantile((replicates[:, 2] - replicates[:, 1]) / replicates[:, 3], [.025, .975])
    rows = [
        {"model": "zero_spread", "hours": int(total), "mae_usd_mwh": reference / total},
        {"model": "ridge_reference", "hours": int(total), "mae_usd_mwh": baseline / total},
        {"model": "ridge_lagged_load_surprises", "hours": int(total), "mae_usd_mwh": enriched / total},
    ]
    return rows, {"paired_hours": int(total), "weeks": len(blocks),
                  "lagged_surprise_minus_reference_mae_usd_mwh": (enriched - baseline) / total,
                  "lower_95": low, "upper_95": high}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=Path("results/nyiso/matched_panel.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("results/nyiso"))
    args = parser.parse_args()
    with gzip.open(args.panel, "rt", newline="") as stream:
        scores, summary = run(list(csv.DictReader(stream)))
    summary.update({"panel_sha256": sha256(args.panel), "analysis_code_sha256": sha256(Path(__file__))})
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "spread_forecast_scores.csv", scores)
    (args.output / "spread_forecast_comparison.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
