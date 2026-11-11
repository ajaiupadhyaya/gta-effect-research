"""Produce matched weather diagnostics and row-level warehouse exclusions."""

import csv
import gzip
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from gta_energy.nyiso import EASTERN
from gta_energy.weather_availability import audit_candidates

from .common import DAY, HOUR, ROOT, stamp, utc, write_rows
from .demand import fit_dates
from .warehouse import ZONES

TEST_START = stamp("2025-01-01T00:00:00+00:00")
TEST_STOP = stamp("2026-01-01T00:00:00+00:00")


def weather_diagnostic(db, predictions):
    weather = {r[0]: r[1:] for r in db.execute("SELECT * FROM weather")}
    groups, pairs = defaultdict(list), defaultdict(dict)
    with gzip.open(predictions, "rt", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["ba"] == "NYIS" and r["horizon"] == "1h_before_start" and r["model"] in ("ridge", "ridge_weather"):
                pairs[int(r["target_end"])][r["model"]] = r
    for start, stop in fit_dates():
        past_high = [r[1] for day, r in weather.items()
                     if utc(start-180*DAY).date().isoformat() <= day < utc(start).date().isoformat()
                     and r[2] <= start-2*HOUR]
        for target, pair in pairs.items():
            if not start <= target < stop or len(pair) != 2:
                continue
            base, alternative = pair["ridge"], pair["ridge_weather"]
            day = (utc(target-HOUR).astimezone(EASTERN).date()).isoformat()
            temperature = weather[day][1]
            group = "above_prior_range" if temperature > max(past_high) else (
                "below_prior_range" if temperature < min(past_high) else "within_prior_range"
            )
            actual = float(base["actual_mw"])
            error0 = abs(actual - float(base["forecast_mw"]))
            error1 = abs(actual - float(alternative["forecast_mw"]))
            for key in (("month", utc(start).strftime("%Y-%m")), ("training_weather_support", group)):
                groups[key].append((error0, error1, float(base["scale_mw"])))
    for (group, level), rows in sorted(groups.items()):
        e0, e1, scale = np.asarray(rows).T
        yield {"group": group, "level": level, "n": len(rows), "base_mae_mw": np.mean(e0),
               "weather_mae_mw": np.mean(e1), "delta_mase": np.mean((e1-e0)/scale),
               "total_delta_scaled_error": np.sum((e1-e0)/scale)}


def row_exclusions(db, predictions):
    scored = defaultdict(set)
    with gzip.open(predictions, "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] == "ridge":
                scored[row["ba"], row["horizon"]].add(int(row["target_end"]))
    for (ba, horizon), keys in sorted(scored.items()):
        load = {r[0] for r in db.execute("SELECT interval_end_utc FROM eia_load WHERE ba=?", (ba,))}
        for end in range(TEST_START, TEST_STOP, HOUR):
            if end in keys:
                continue
            yield {"dataset": "load_forecast", "group": ba, "horizon": horizon, "utc": utc(end).isoformat(),
                   "reason": "missing or invalid demand label" if end not in load else "missing eligible seasonal input"}


def run(inputs, db_path):
    output = ROOT / "results"
    predictions = output / "demand_predictions.csv.gz"
    with sqlite3.connect(db_path) as db:
        write_rows(output / "weather_diagnostics.csv", weather_diagnostic(db, predictions))
        write_rows(ROOT / "audit/model_exclusions.csv", row_exclusions(db, predictions))
        coverage = []
        for ba in ZONES:
            counts = Counter(utc(end).strftime("%Y-%m") for (end,) in db.execute(
                "SELECT interval_end_utc FROM eia_load WHERE ba=? AND interval_end_utc>=? AND interval_end_utc<?",
                (ba, TEST_START, TEST_STOP)))
            for start, stop in fit_dates():
                month = utc(start).strftime("%Y-%m")
                total = (stop-start)//HOUR
                coverage.append({"ba": ba, "month_utc": month, "expected": total,
                                 "retained": counts[month], "missing_or_invalid": total-counts[month]})
        write_rows(output / "coverage_by_month.csv", coverage)
    hrrr = audit_candidates(inputs / "hrrr", utc(stamp("2025-11-20T02:00:00+00:00")),
                           utc(stamp("2025-11-20T04:00:00+00:00")))
    write_rows(ROOT / "audit/hrrr_asof.csv", hrrr)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--database", type=Path, default=ROOT / "data/processed/research.sqlite")
    args = parser.parse_args()
    run(args.inputs, args.database)
