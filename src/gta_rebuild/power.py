"""Inject illustrative local-time gameplay shocks into complete historical windows."""

import argparse
import sqlite3
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from gta_energy.launch import window_rows

from .common import ROOT, SEED, utc, write_rows
from .warehouse import ZONES

AMPLITUDES = (0, 10, 30, 100, 250, 500, 1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000, 30000, 40000, 60000, 80000)
SCENARIOS = (
    ("substitution", 1_000_000, .02, -50, 1),
    ("illustrative_base", 3_000_000, .10, 100, 4),
    ("illustrative_upper", 10_000_000, .25, 200, 8),
)


def placebo_days(year):
    day, stop = date(year, 9, 1), date(year, 12, 1)
    veterans = date(year, 11, 11)
    excluded = {veterans, date(year, 11, 10) if veterans.weekday() == 5 else veterans}
    while day < stop:
        if day.weekday() == 3 and day not in excluded and not (day.month == 11 and 22 <= day.day <= 28):
            yield day
        day += timedelta(days=1)


def windows(loads):
    days, error, forecast = [], [], []
    for year in range(2022, 2026):
        for day in placebo_days(year):
            panel = []
            for ba, name in ZONES.items():
                zone = ZoneInfo(name)
                cutoff = datetime.combine(day - timedelta(days=9), time.min, zone)
                panel.append(list(window_rows(ba, zone, day, loads[ba], cutoff)))
            if any(row["error_mw"] is None for group in panel for row in group):
                continue
            days.append(day)
            error.append([[row["error_mw"] for row in group] for group in panel])
            forecast.append([[row["forecast_mw"] for row in group] for group in panel])
    return days, np.asarray(error), np.asarray(forecast)


def finite_cutoff(null, alpha=.05):
    cal = np.sort(abs(null))
    rank = int(np.ceil((len(cal) + 1) * (1-alpha)))
    return cal[rank - 1] if rank <= len(cal) else np.inf


def centered_errors(error, months, training):
    result = error.copy()
    for month in sorted(set(months)):
        mask = months == month
        result[mask] -= np.median(error[mask & training], axis=0)
    return result


def experiments(days, error, expected, residual_method):
    years = np.asarray([day.year for day in days])
    months = np.asarray([day.month for day in days])
    rng = np.random.default_rng(SEED)
    outcomes = []
    for duration in (1, 4, 8):
        for spatial in ("equal", "baseline_load"):
            for mismatch in (0, .6):
                for direction in ("positive", "negative"):
                    rows = []
                    signed = 1 if direction == "positive" else -1
                    for year in sorted(set(years)):
                        test = years == year
                        baseload = np.median(expected[~test, :, :duration], axis=(0, 2))
                        weights = np.ones(len(ZONES)) if spatial == "equal" else baseload
                        weights = weights / weights.sum()
                        template = np.repeat(weights[:, None], duration, axis=1)
                        denominator = np.sum(template**2)
                        def projection(errors):
                            return np.sum(errors[:, :, :duration] * template, axis=(1, 2)) / denominator

                        if residual_method == "month_centered":
                            out = projection(centered_errors(error, months, ~test))[test]
                            calibration = np.concatenate([
                                projection(centered_errors(error, months, ~test & (years != other)))[years == other]
                                for other in sorted(set(years) - {year})
                            ])
                        else:
                            all_scores = projection(error)
                            out, calibration = all_scores[test], all_scores[~test]
                        threshold = finite_cutoff(calibration)
                        perturb = np.exp(mismatch * rng.standard_normal((64, len(weights))))
                        true = perturb * weights
                        true /= true.sum(axis=1, keepdims=True)
                        response = (true @ weights) / np.sum(weights**2)
                        rows.append((out, threshold, response))
                    for amplitude in AMPLITUDES:
                        scores = [np.mean(abs(x[:, None] + signed * amplitude * response) > c)
                                  for x, c, response in rows]
                        weighted = np.average(scores, weights=[len(x) for x, _, _ in rows])
                        outcomes.append({"residual_method": residual_method, "duration_hours": duration, "weight_pattern": spatial,
                                         "log_weight_noise_sd": mismatch, "direction": direction,
                                         "panel_peak_mw": amplitude, "nominal_two_sided_alpha": .05,
                                         "historical_windows": len(days), "mean_detection_rate": weighted,
                                         "min_year_detection": min(scores), "max_year_detection": max(scores)})
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=ROOT / "data/processed/research.sqlite")
    args = parser.parse_args()
    with sqlite3.connect(args.database) as db:
        loads = {ba: {utc(end): value for end, value in db.execute(
            "SELECT interval_end_utc,mw FROM eia_load WHERE ba=?", (ba,))} for ba in ZONES}
    days, error, expected = windows(loads)
    output = ROOT / "results"
    tests = [row for method in ("uncentered", "month_centered")
             for row in experiments(days, error, expected, method)]
    write_rows(output / "power_analysis.csv", tests)
    groups = {}
    for row in tests:
        key = (row["residual_method"], row["duration_hours"], row["weight_pattern"],
               row["log_weight_noise_sd"], row["direction"])
        groups.setdefault(key, []).append(row)
    write_rows(output / "power_thresholds.csv", (
        {"residual_method": key[0], "duration_hours": key[1], "weight_pattern": key[2],
         "log_weight_noise_sd": key[3], "direction": key[4], "historical_windows": len(days),
         "empirical_false_positive_rate": rows[0]["mean_detection_rate"],
         "first_grid_point_at_80pct_mw": next((r["panel_peak_mw"] for r in rows
                                              if r["mean_detection_rate"] >= .8), None)}
        for key, rows in groups.items()
    ))
    write_rows(output / "physical_scenarios.csv", (
        {"scenario": name, "hypothetical_eligible_households": households,
         "simultaneous_participation": share, "net_incremental_watts": watts, "duration_hours": duration,
         "sum_of_local_ba_peaks_mw": households*share*watts/1e6,
         "panel_energy_mwh": households*share*watts*duration/1e6}
        for name, households, share, watts, duration in SCENARIOS
    ))
    write_rows(output / "panel_placebos.csv", (
        {"date_local": day.isoformat(), "authorities": len(ZONES),
         "mean_24h_sum_local_error_mw": np.mean(errors.sum(axis=0)),
         "four_hour_sum_local_error_mw": np.mean(errors[:, :4].sum(axis=0)),
         "mean_24h_sum_local_forecast_mw": np.mean(predictions.sum(axis=0))}
        for day, errors, predictions in zip(days, error, expected, strict=True)
    ))


if __name__ == "__main__":
    main()
