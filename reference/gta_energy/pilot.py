"""Validate EIA-930 and run the historical load-only pilot."""

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

HOUR = timedelta(hours=1)
WEEK = 168 * HOUR
SOURCE_FIELDS = {"Balancing Authority", "UTC Time at End of Hour", "Demand (MW)"}
BASELINES = ("prior_day", "prior_week", "four_week_median")
EIA_FORMAT = "%m/%d/%Y %I:%M:%S %p"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parse_utc(value):
    return datetime.fromisoformat(value).astimezone(timezone.utc)


def hours(start, stop):
    while start < stop:
        yield start
        start += HOUR


def read_load(path, authorities, cutoff):
    loads = defaultdict(dict)
    diagnostics = defaultdict(lambda: dict(rows=0, invalid_mw=0, duplicates=0))
    seen = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not SOURCE_FIELDS.issubset(reader.fieldnames or ()):
            raise ValueError("Expected the EIA-930 balance CSV schema")
        for row in reader:
            ba = row["Balancing Authority"]
            if ba not in authorities:
                continue
            hour_end = datetime.strptime(
                row["UTC Time at End of Hour"], EIA_FORMAT
            ).replace(tzinfo=timezone.utc)
            if hour_end >= cutoff:
                raise ValueError("Pilot input includes timestamps at or beyond the historical cutoff")
            if hour_end != hour_end.replace(minute=0, second=0, microsecond=0):
                raise ValueError(f"Off-grid EIA-930 timestamp for {ba} at {hour_end}")
            counts = diagnostics[ba]
            counts["rows"] += 1
            if hour_end in seen[ba]:
                counts["duplicates"] += 1
                loads[ba].pop(hour_end, None)
                continue
            seen[ba].add(hour_end)
            try:
                mw = float(row["Demand (MW)"])
            except (TypeError, ValueError):
                mw = math.nan
            if math.isfinite(mw) and mw > 0:
                loads[ba][hour_end] = mw
            else:
                counts["invalid_mw"] += 1

    for ba in authorities:
        if not seen[ba]:
            raise ValueError(f"No rows for requested balancing authority {ba}")
        first, last = min(seen[ba]), max(seen[ba])
        diagnostics[ba].update(
            first_hour_end_utc=first.isoformat(),
            last_hour_end_utc=last.isoformat(),
            missing_rows=int((last - first) / HOUR) + 1 - len(seen[ba]),
            valid_hours=len(loads[ba]),
        )
    return loads, diagnostics


def launch_hours(local_day, zone):
    start = datetime.combine(local_day, time.min, zone).astimezone(timezone.utc)
    return hours(start + HOUR, start + 25 * HOUR)


def forecasts(load, target):
    """Forecast at target end minus 2 hours, one hour before target start."""
    daily = load.get(target - 24 * HOUR)
    weekly = [load.get(target - offset * WEEK) for offset in range(1, 5)]
    if daily is None or any(value is None for value in weekly):
        return None
    return daily, weekly[0], statistics.median(weekly)


def training_scale(load, fold_start):
    # Assume a one-hour publication lag and issue at fold_start minus two hours.
    last_observable = fold_start - 3 * HOUR
    differences = [
        abs(load[end] - load[end - WEEK])
        for end in hours(fold_start - 56 * 24 * HOUR, last_observable + HOUR)
        if end in load and end - WEEK in load
    ]
    return statistics.mean(differences) if differences else 0


def metric_rows(errors):
    for (ba, model, group), samples in sorted(errors.items()):
        values = [error for error, _ in samples]
        scaled = [abs(error) / scale for error, scale in samples if scale > 0]
        yield {
            "ba": ba,
            "model": model,
            "group": group,
            "hours": len(samples),
            "mae_mw": statistics.mean(map(abs, values)),
            "rmse_mw": math.sqrt(statistics.mean(error**2 for error in values)),
            "bias_mw_actual_minus_predicted": statistics.mean(values),
            "mase": statistics.mean(scaled) if scaled else None,
            "mase_hours": len(scaled),
        }


def run_backtest(loads, pilot):
    first = parse_utc(pilot["first_target_utc"])
    stop = parse_utc(pilot["stop_target_utc"])
    errors = defaultdict(list)
    residuals = defaultdict(dict)
    coverage = {}
    for ba, zone_name in pilot["balancing_authorities"].items():
        zone = ZoneInfo(zone_name)
        load = loads[ba]
        fold = first
        while fold < stop:
            scale = training_scale(load, fold)
            for target in hours(fold, min(fold + WEEK, stop)):
                predictions = forecasts(load, target)
                if target not in load or predictions is None:
                    continue
                local_start = (target - HOUR).astimezone(zone)
                segment = "weekday_07_22" if (
                    local_start.weekday() < 5 and 7 <= local_start.hour < 23
                ) else "other_hours"
                for model, prediction in zip(BASELINES, predictions, strict=True):
                    error = load[target] - prediction
                    errors[ba, model, "all"].append((error, scale))
                    errors[ba, model, segment].append((error, scale))
                    if model == "four_week_median":
                        residuals[ba][target] = (error, prediction)
            fold += WEEK
        coverage[ba] = {"eligible_hours": int((stop - first) / HOUR),
                        "scored_hours": len(residuals[ba])}
    return list(metric_rows(errors)), residuals, coverage


def placebo_rows(residuals, pilot):
    for ba, zone in pilot["balancing_authorities"].items():
        for day in pilot["placebo_local_dates"]:
            window = list(launch_hours(date.fromisoformat(day), ZoneInfo(zone)))
            scored = [residuals[ba][end] for end in window if end in residuals[ba]]
            complete = len(scored) == len(window)
            yield {
                "ba": ba,
                "date_local": day,
                "first_hour_start_utc": (window[0] - HOUR).isoformat(),
                "hours": len(scored),
                "mean_residual_mw": statistics.mean(row[0] for row in scored) if complete else None,
                "percent_of_forecast": (
                    100 * sum(row[0] for row in scored) / sum(row[1] for row in scored)
                    if complete else None
                ),
            }


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No results for {path.name}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path("data/raw/EIA930_BALANCE_2025_Jul_Dec.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    study_path = Path("configs/study.json")
    study = json.loads(study_path.read_text())
    sources = json.loads(Path("configs/data_sources.json").read_text())
    manifest = json.loads(Path("manifests/run_manifest.json").read_text())
    if sha256(Path(manifest["preregistration"]["path"])) != manifest["preregistration"]["sha256"]:
        parser.error("Preregistration hash does not match the manifest")
    if sha256(study_path) != manifest["study_config_sha256"]:
        parser.error("Study configuration hash does not match the manifest")
    if not args.input.is_file():
        parser.error(f"Missing EIA-930 CSV at {args.input}. See README.md for the source.")
    digest = sha256(args.input)
    if digest != sources["pilot_load"]["sha256"]:
        parser.error("CSV checksum differs from the pilot vintage. Preserve and version new extracts.")
    pilot = study["pilot"]
    loads, diagnostics = read_load(
        args.input, pilot["balancing_authorities"], parse_utc(study["historical_data_before_utc"])
    )
    metrics, residuals, coverage = run_backtest(loads, pilot)
    placebos = list(placebo_rows(residuals, pilot))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "forecast_metrics.csv", metrics)
    write_csv(args.output / "placebos.csv", placebos)
    metadata = {
        "source_sha256": digest,
        "study_config_sha256": manifest["study_config_sha256"],
        "preregistration_sha256": manifest["preregistration"]["sha256"],
        "python": platform.python_version(),
        "hardware": platform.machine(),
        "validation": diagnostics,
        "evaluation_coverage": coverage,
    }
    (args.output / "pilot_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
