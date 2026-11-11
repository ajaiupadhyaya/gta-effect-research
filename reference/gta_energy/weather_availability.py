"""Audit archived NOAA HRRR forecast cycles against an as-of cutoff."""

import argparse
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from gta_energy.pilot import parse_utc, sha256, write_csv

FIELDS = ("TMP", "DPT")
BUCKET = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"


def read_cycle(index_path):
    messages = {}
    for line in index_path.read_text().splitlines():
        fields = line.split(":")
        if len(fields) < 6 or fields[3] not in FIELDS or fields[4] != "2 m above ground":
            continue
        reference = datetime.strptime(fields[2], "d=%Y%m%d%H").replace(tzinfo=timezone.utc)
        lead = re.fullmatch(r"(\d+) hour fcst", fields[5])
        if lead and fields[3] not in messages:
            messages[fields[3]] = reference, int(lead[1])
    if set(messages) != set(FIELDS) or len(set(messages.values())) != 1:
        raise ValueError(f"Expected consistent 2 m temperature and dew-point messages in {index_path}")
    initialized, lead_hours = messages["TMP"]
    return initialized, initialized + timedelta(hours=lead_hours)


def archive_modified(path):
    timestamps = [
        parsedate_to_datetime(line.split(":", 1)[1].strip())
        for line in path.read_text().splitlines()
        if line.lower().startswith("last-modified:")
    ]
    if len(timestamps) != 1 or timestamps[0].utcoffset() is None:
        raise ValueError(f"Expected a single time-zone-aware Last-Modified header in {path}")
    return timestamps[0].astimezone(timezone.utc)


def audit_candidates(directory, issue, valid):
    rows = []
    for index in sorted(directory.glob("*.grib2.idx")):
        initialized, valid_time = read_cycle(index)
        grid_name = index.stem
        grid_metadata = archive_modified(directory / f"{grid_name}.headers")
        index_metadata = archive_modified(directory / f"{index.name}.headers")
        available = max(grid_metadata, index_metadata)
        rows.append({
            "grid_url": f"{BUCKET}/hrrr.{initialized:%Y%m%d}/conus/{grid_name}",
            "index_sha256": sha256(index),
            "initialized_utc": initialized.isoformat(),
            "weather_valid_utc": valid_time.isoformat(),
            "grid_last_modified_utc": grid_metadata.isoformat(),
            "index_last_modified_utc": index_metadata.isoformat(),
            "asof_utc": issue.isoformat(),
            "matches_requested_valid_hour": valid_time == valid,
            "eligible": valid_time == valid and initialized <= issue and available <= issue,
            "selected": False,
        })
    eligible = [row for row in rows if row["eligible"]]
    if eligible:
        max(eligible, key=lambda row: row["initialized_utc"])["selected"] = True
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", required=True, type=Path)
    parser.add_argument("--issue-utc", required=True, type=parse_utc)
    parser.add_argument("--valid-utc", required=True, type=parse_utc)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = audit_candidates(args.archive_dir, args.issue_utc, args.valid_utc)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
