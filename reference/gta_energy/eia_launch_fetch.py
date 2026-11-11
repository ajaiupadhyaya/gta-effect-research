"""Fetch an EIA-930 launch extract after the verified gameplay window."""

import argparse
import csv
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen
from zoneinfo import ZoneInfo

from gta_energy.launch import DONOR_WEEKS, validate_event
from gta_energy.pilot import EIA_FORMAT, launch_hours, parse_utc, sha256

ROUTE = "https://api.eia.gov/v2/electricity/rto/region-data/data/"
FIELDS = ["Balancing Authority", "UTC Time at End of Hour", "Demand (MW)"]


def normalized_rows(records, authority, start, stop):
    seen = set()
    for row in records:
        hour = parse_utc(row["period"] + "Z")
        if (row["respondent"] != authority or row["type"] != "D"
                or row["value-units"] not in ("megawatthours", "megawatts")
                or not start <= hour <= stop or hour in seen
                or hour != hour.replace(minute=0, second=0, microsecond=0)):
            raise ValueError(f"EIA response has an unexpected series, units or timestamp for {authority}")
        seen.add(hour)
        # One-hour MWh and time-weighted mean MW have the same numerical value.
        yield (authority, hour.strftime(EIA_FORMAT), row["value"])


def fetch(authority, start, stop, key):
    params = {
        "frequency": "hourly", "data[0]": "value", "facets[respondent][]": authority,
        "facets[type][]": "D", "start": start.strftime("%Y-%m-%dT%H"),
        "end": stop.strftime("%Y-%m-%dT%H"),
        "sort[0][column]": "period", "sort[0][direction]": "asc", "length": 5000,
    }
    try:
        with urlopen(ROUTE + "?" + urlencode({**params, "api_key": key}), timeout=30) as stream:
            response = json.load(stream)["response"]
    except HTTPError as error:
        raise ValueError(f"EIA returned HTTP {error.code} for {authority}") from None
    except (URLError, TimeoutError, KeyError, ValueError):
        raise ValueError(f"Could not obtain a valid EIA response for {authority}") from None
    records = response["data"]
    if not records or int(response["total"]) != len(records):
        raise ValueError(f"EIA returned an empty or incomplete page for {authority}")
    return {"public_query_parameters": params, "data": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    study_path = Path("configs/study.json")
    freeze = json.loads(Path("manifests/run_manifest.json").read_text())
    if sha256(study_path) != freeze["study_config_sha256"]:
        parser.error("Study configuration hash does not match the manifest")
    study = json.loads(study_path.read_text())
    authorities = study["pilot"]["balancing_authorities"]
    planned = date.fromisoformat(study["release_local_date"])
    evidence = json.loads(args.release_evidence.read_text())
    try:
        validate_event(evidence, planned, authorities, datetime.now(timezone.utc))
    except ValueError as error:
        parser.error(str(error))
    key = os.environ.get("EIA_API_KEY")
    if not key:
        parser.error("Set EIA_API_KEY in the local environment")
    if args.output.exists():
        parser.error("Choose a fresh output directory for this retrieval vintage")
    earliest = planned - timedelta(weeks=max(DONOR_WEEKS))
    captures, records = [], []
    for authority, zone_name in authorities.items():
        zone = ZoneInfo(zone_name)
        start = next(launch_hours(earliest, zone))
        stop = list(launch_hours(planned, zone))[-1]
        try:
            capture = fetch(authority, start, stop, key)
            records.extend(normalized_rows(capture["data"], authority, start, stop))
        except ValueError as error:
            parser.error(str(error))
        captures.append(capture)
    args.output.mkdir(parents=True)
    snapshot = args.output / "eia_response_data.json"
    snapshot.write_text(json.dumps(captures, indent=2) + "\n")
    normalized = args.output / "launch_load.csv"
    with normalized.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(records)
    metadata = {"route": ROUTE, "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                "response_data_sha256": sha256(snapshot), "normalized_sha256": sha256(normalized)}
    (args.output / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
