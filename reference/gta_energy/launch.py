"""Replay the launch fallback on historical Thursdays and gate live analysis."""

import argparse
import json
import statistics
from collections import defaultdict
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import numpy as np

from gta_energy.historical import load_archives, placebo_dates
from gta_energy.pilot import HOUR, launch_hours, parse_utc, read_load, sha256, write_csv

DONOR_WEEKS = (2, 3, 4, 5)


def donor_forecast(load, target_end, zone, cutoff):
    local_start = (target_end - HOUR).astimezone(zone)
    values = []
    for weeks in DONOR_WEEKS:
        candidate = local_start.replace(tzinfo=None) - timedelta(weeks=weeks)
        first = candidate.replace(tzinfo=zone, fold=0)
        second = candidate.replace(tzinfo=zone, fold=1)
        if first.utcoffset() != second.utcoffset():
            return None
        end = first.astimezone(timezone.utc) + HOUR
        if end >= cutoff or end not in load:
            return None
        values.append(load[end])
    return statistics.median(values)


def window_rows(ba, zone, day, load, cutoff):
    for hour, target in enumerate(launch_hours(day, zone)):
        actual = load.get(target)
        expected = donor_forecast(load, target, zone, cutoff)
        yield {
            "ba": ba, "date_local": day.isoformat(), "operating_hour": hour,
            "hour_end_utc": target.isoformat(), "actual_mw": actual, "forecast_mw": expected,
            "error_mw": actual - expected if actual is not None and expected is not None else None,
        }


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["ba"], row["date_local"]].append(row)
    for (ba, day), window in sorted(grouped.items()):
        scored = [row for row in window if row["error_mw"] is not None]
        yield {
            "ba": ba, "date_local": day, "hours": len(scored),
            "mean_error_mw": statistics.mean(r["error_mw"] for r in scored) if len(scored) == 24 else None,
            "percent_of_forecast": 100 * sum(r["error_mw"] for r in scored)
            / sum(r["forecast_mw"] for r in scored) if len(scored) == 24 else None,
        }


def historical_rows(loads, authorities):
    for ba, name in authorities.items():
        zone = ZoneInfo(name)
        for year in range(2022, 2026):
            for day in placebo_dates(year):
                cutoff = datetime.combine(day - timedelta(days=9), time.min, zone)
                yield from window_rows(ba, zone, day, loads[ba], cutoff)


def validate_event(evidence, planned, authorities, now):
    url = urlparse(evidence["source_url"])
    if url.scheme != "https" or url.hostname not in (
        "rockstargames.com", "www.rockstargames.com", "support.rockstargames.com",
    ):
        raise ValueError("Expected first-party Rockstar rollout evidence")
    if evidence.get("actual_local_date") != planned.isoformat() or evidence.get("actual_local_time") != "00:00":
        raise ValueError("Actual unlock differs from the protocol. Amend before opening outcome data.")
    latest = max(list(launch_hours(planned, ZoneInfo(zone)))[-1]
                 for zone in authorities.values())
    verified = parse_utc(evidence["verified_utc"])
    first = min(next(launch_hours(planned, ZoneInfo(zone))) - HOUR for zone in authorities.values())
    if now < latest or not first <= verified <= now:
        raise ValueError("Actual rollout and completed 24-hour windows are required before analysis")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", required=True, type=Path)
    parser.add_argument("--launch-load", type=Path)
    parser.add_argument("--release-evidence", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/launch"))
    args = parser.parse_args()
    study_path = Path("configs/study.json")
    manifest = json.loads(Path("manifests/run_manifest.json").read_text())
    if sha256(study_path) != manifest["study_config_sha256"]:
        parser.error("Study configuration hash does not match the manifest")
    if sha256(Path(manifest["preregistration"]["path"])) != manifest["preregistration"]["sha256"]:
        parser.error("Preregistration hash does not match the manifest")
    fallback = json.loads(Path("manifests/launch_fallback.json").read_text())
    if sha256(Path(fallback["path"])) != fallback["sha256"]:
        parser.error("Fallback protocol hash does not match the manifest")
    study = json.loads(study_path.read_text())
    authorities = study["pilot"]["balancing_authorities"]
    cutoff = parse_utc(study["historical_data_before_utc"])
    day = date.fromisoformat(study["release_local_date"])
    if bool(args.launch_load) != bool(args.release_evidence):
        parser.error("Specify both launch load and release evidence, or neither")
    if args.launch_load:
        evidence = json.loads(args.release_evidence.read_text())
        try:
            validate_event(evidence, day, authorities, datetime.now(timezone.utc))
        except ValueError as error:
            parser.error(str(error))

    provenance = Path("manifests/historical_load_provenance.csv")
    loads, _ = load_archives(args.archive_dir, authorities, cutoff, provenance)
    historical = list(historical_rows(loads, authorities))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "placebo_hourly.csv", historical)
    write_csv(args.output / "placebo_daily.csv", list(summarize(historical)))
    status = {
        "gameplay_outcomes_inspected": False, "release_status": "scheduled",
        "primary_exposure_estimate": "withheld pending qualified exposure data and crosswalk",
        "fallback_protocol_sha256": fallback["sha256"],
        "preregistration_sha256": manifest["preregistration"]["sha256"],
        "historical_provenance_sha256": sha256(provenance),
    }
    if args.launch_load:
        live, _ = read_load(args.launch_load, authorities, parse_utc("2100-01-01T00:00:00Z"))
        errors = defaultdict(list)
        for row in historical:
            if row["error_mw"] is not None:
                errors[row["ba"], row["operating_hour"]].append(row["error_mw"])
        launch = []
        for ba, name in authorities.items():
            for row in window_rows(ba, ZoneInfo(name), day, live[ba], cutoff):
                samples = errors[ba, row["operating_hour"]]
                low, high = np.quantile(samples, [0.1, 0.9]) if len(samples) >= 12 else (None, None)
                center = row["forecast_mw"]
                row.update({"historical_band_low_mw": center + low if center is not None and low is not None else None,
                            "historical_band_high_mw": center + high if center is not None and high is not None else None})
                launch.append(row)
        write_csv(args.output / "launch_hourly.csv", launch)
        write_csv(args.output / "launch_daily.csv", list(summarize(launch)))
        status.update({"gameplay_outcomes_inspected": True, "release_status": "verified by analyst",
                       "release_evidence": evidence, "launch_load_sha256": sha256(args.launch_load)})
    (args.output / "status.json").write_text(json.dumps(status, indent=2) + "\n")


if __name__ == "__main__":
    main()
