"""Validate a daily Wikimedia attention extract for retrospective use."""

import argparse
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from gta_energy.pilot import parse_utc, sha256

DAY = timedelta(days=1)
PUBLICATION_BUFFER = 3 * DAY
ARTICLE = "Grand_Theft_Auto_VI"
START = date(2022, 1, 1)
STOP = date(2026, 1, 1)
SOURCE = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
    f"en.wikipedia.org/all-access/user/{ARTICLE}/daily/20220101/20251231"
)


def read_daily_views(path):
    values = {}
    for item in json.loads(path.read_text())["items"]:
        labels = {"article": ARTICLE, "granularity": "daily",
                  "project": "en.wikipedia", "access": "all-access", "agent": "user"}
        if any(item[key] != expected for key, expected in labels.items()):
            raise ValueError("Unexpected article, project, or query filter")
        timestamp = datetime.strptime(item["timestamp"], "%Y%m%d%H")
        day = timestamp.date()
        count = item["views"]
        if (timestamp.hour != 0 or not START <= day < STOP or day in values
                or type(count) is not int or count < 0):
            raise ValueError(f"Invalid timestamp or view count for {day}")
        values[day] = count
    return values


def attention_asof(values, issue):
    """Use a fixed 72-hour buffer after the UTC observation day closes."""
    if issue.utcoffset() is None:
        raise ValueError("Attention cutoff must be time-zone-aware")
    day = (issue.astimezone(timezone.utc) - PUBLICATION_BUFFER).date() - DAY
    return day, values.get(day)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--retrieved-utc", required=True, type=parse_utc)
    args = parser.parse_args()
    values = read_daily_views(args.input)
    span = (STOP - START).days
    report = {
        "url": SOURCE,
        "sha256": sha256(args.input),
        "retrieved_utc": args.retrieved_utc.isoformat(),
        "terms_url": "https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/documentation/access-policy.html",
        "first_requested_day_utc": START.isoformat(),
        "last_requested_day_utc": (STOP - DAY).isoformat(),
        "days_expected": span,
        "days_returned": len(values),
        "missing_days": [(START + offset * DAY).isoformat()
                         for offset in range(span) if START + offset * DAY not in values],
        "coverage_geography": "Global English-language Wikipedia",
        "forecast_use": "Exploratory only. Issue-time history is not verified.",
        "assumed_buffer_after_utc_day_end_hours": PUBLICATION_BUFFER.total_seconds() / 3600,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
