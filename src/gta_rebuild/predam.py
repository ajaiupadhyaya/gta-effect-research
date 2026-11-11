"""Test a separate pre-DAM spread forecast without target cleared prices."""

import argparse
import sqlite3
from collections import defaultdict
from datetime import datetime, time, timedelta
from pathlib import Path

import numpy as np

from gta_energy.nyiso import EASTERN, ZONE_IDS

from .common import DAY, HOUR, ROOT, bootstrap_delta, stamp, utc, write_rows
from .demand import boosted
from .markets import MONTHS, markets
from .warehouse import eligible


def bid_origin(interval_start):
    local = utc(interval_start).astimezone(EASTERN)
    return stamp(datetime.combine(local.date() - timedelta(days=1), time(4, 55), EASTERN))


def features(row, panel):
    start, zone = row["interval_start_utc"], row["zone"]
    cutoff = bid_origin(start)
    local = utc(start).astimezone(EASTERN)
    expected = [ZONE_IDS[zone] - 61752, local.hour, local.weekday(),
                np.sin(2*np.pi*local.month/12), np.cos(2*np.pi*local.month/12)]
    for lag in (48, 72, 168):
        old = panel.get((zone, start - lag*HOUR))
        spread = surprise = np.nan
        if old and eligible(max(old["da_archive_utc"], old["rt_archive_utc"]), cutoff):
            spread = old["rt"] - old["da"]
        if old and eligible(max(old["load_archive_utc"], old["forecast_archive_utc"]), cutoff):
            surprise = old["actual_mw"] - old["forecast_mw"]
        expected.extend((spread, surprise))
    return expected


def evaluate(panel):
    lookup = {(row["zone"], row["interval_start_utc"]): row for row in panel}
    starts = np.array([r["interval_start_utc"] for r in panel])
    issues = np.array([bid_origin(start) for start in starts])
    publish = np.array([max(r["da_archive_utc"], r["rt_archive_utc"]) for r in panel])
    y = np.array([r["rt"] - r["da"] for r in panel])
    x = np.asarray([features(r, lookup) for r in panel])
    times, errors = [], defaultdict(list)
    for month in MONTHS:
        start = stamp(f"2025-{month:02d}-01T00:00:00+00:00")
        stop = stamp(f"2025-{month+1:02d}-01T00:00:00+00:00") if month < 12 else stamp("2026-01-01T05:00:00+00:00")
        test = (starts >= start) & (starts < stop)
        cutoff = issues[test].min()
        fit = (starts >= start-120*DAY) & (starts < cutoff) & (publish <= cutoff)
        begin_valid = start - 21*DAY
        validation = fit & (starts >= begin_valid)
        inner_cut = issues[validation].min()
        inner = fit & (starts < inner_cut) & (publish <= inner_cut)
        levels = defaultdict(list)
        for idx in np.flatnonzero(fit):
            levels[tuple(x[idx,:3])].append(y[idx])
        medians = {key: np.median(values) for key, values in levels.items()}
        fallback = np.median(y[fit])
        median = np.array([medians.get(tuple(row[:3]), fallback) for row in x[test]])
        rounds = min((45, 100), key=lambda k: np.mean(abs(
            y[validation] - boosted(x[inner], y[inner], x[validation], k, "quantile", .5)
        )))
        pred = boosted(x[fit], y[fit], x[test], rounds, "quantile", .5)
        times.extend(starts[test])
        for name, value in (("zero", 0), ("seasonal_median", median), ("boosted_archive_lags", pred)):
            errors[name].extend(abs(y[test] - value))
    scores = [{"model": name, "matched_zone_hours": len(values),
               "mae_usd_mwh": np.mean(values), "rmse_usd_mwh": np.sqrt(np.mean(np.asarray(values)**2))}
              for name, values in errors.items()]
    intervals = []
    for ref in ("zero", "seasonal_median"):
        delta = np.asarray(errors["boosted_archive_lags"]) - errors[ref]
        for days in (3, 7, 14):
            est, low, high, blocks = bootstrap_delta(times, delta, days)
            intervals.append({"challenger": "boosted_archive_lags", "reference": ref,
                              "block_days": days, "blocks": blocks, "delta_mae": est,
                              "lower_95": low, "upper_95": high})
    return scores, intervals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=ROOT / "data/processed/research.sqlite")
    args = parser.parse_args()
    with sqlite3.connect(args.database) as db:
        scores, intervals = evaluate(markets(db))
    write_rows(ROOT / "results/predam_scorecard.csv", scores)
    write_rows(ROOT / "results/predam_contrasts.csv", intervals)
