"""Match NYISO hourly load, forecasts, and prices for a historical market study."""

import argparse
import csv
import gzip
import io
import json
import math
import re
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zipfile import ZipFile
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import t

from gta_energy.pilot import HOUR, sha256, write_csv

EASTERN = ZoneInfo("America/New_York")
ZONE_IDS = dict(zip(
    ("WEST", "GENESE", "CENTRL", "NORTH", "MHK VL", "CAPITL",
     "HUD VL", "MILLWD", "DUNWOD", "N.Y.C.", "LONGIL"),
    range(61752, 61763), strict=True,
))
KINDS = ("palIntegrated", "isolf", "damlbmp", "rtlbmp", "lfweather")
STATIONS = {"ALB", "BUF", "LGA"}
STAMP = re.compile(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}(?::00)?$")
START, STOP = date(2025, 1, 1), date(2026, 1, 1)


def archive_kind(name):
    match = re.fullmatch(r"\d{8}(palIntegrated|isolf|damlbmp_zone|rtlbmp_zone|lfweather)_csv.zip", name)
    if not match:
        raise ValueError(f"Unknown archive: {name}")
    return match[1].removesuffix("_zone")


def utc_occurrences(local):
    """Return the real UTC hours represented by a local wall-clock stamp."""
    candidates = set()
    for fold in (0, 1):
        utc = local.replace(tzinfo=EASTERN, fold=fold).astimezone(timezone.utc)
        if utc.astimezone(EASTERN).replace(tzinfo=None) == local:
            candidates.add(utc)
    return sorted(candidates)


def parse_hour(value):
    if not STAMP.fullmatch(value):
        raise ValueError(f"Unexpected hourly timestamp {value}")
    return datetime.strptime(value[:16], "%m/%d/%Y %H:%M")


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def zip_csv(path):
    with ZipFile(path) as archive:
        for member in sorted(archive.infolist(), key=lambda item: item.filename):
            if not re.fullmatch(r"\d{8}[A-Za-z_]+\.csv", member.filename):
                continue
            target = datetime.strptime(member.filename[:8], "%Y%m%d").date()
            with archive.open(member) as raw:
                reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig"))
                yield target, datetime(*member.date_time), reader


def load_weather(rows, issue_day, modified, weather):
    if modified.date() != issue_day or modified.hour >= 12:
        return
    for row in rows:
        if row["Vintage"] != "Forecast" or row["Station ID"] not in STATIONS:
            continue
        issue = datetime.strptime(row["Forecast Date"], "%m/%d/%Y").date()
        valid = datetime.strptime(row["Vintage Date"], "%m/%d/%Y").date()
        if issue != issue_day or valid - issue != timedelta(days=1):
            continue
        low, high = number(row["Min Temp"]), number(row["Max Temp"])
        if low is not None and high is not None and low <= high:
            key = valid, row["Station ID"]
            if key in weather:
                raise ValueError(f"Duplicate weather key {key}")
            weather[key] = low, high


def read_day(kind, day, modified, rows, result, skipped):
    if kind == "isolf" and modified.date() >= day:
        skipped["forecast_files_without_prior_day_timestamp"] += 1
        return
    grouped = defaultdict(list)
    for row in rows:
        local = parse_hour(row["Time Stamp"])
        if local.date() != day:
            continue
        if kind == "isolf":
            for zone in ZONE_IDS:
                grouped[zone, local].append((number(row[zone.title()]), None))
            continue
        zone = row["Name"]
        if zone not in ZONE_IDS:
            continue
        if int(row["PTID"]) != ZONE_IDS[zone]:
            raise ValueError(f"Unexpected PTID for {zone}")
        field = "Integrated Load" if kind == "palIntegrated" else "LBMP ($/MWHr)"
        grouped[zone, local].append((number(row[field]), row.get("Time Zone")))

    for (zone, local), values in grouped.items():
        occurrences = utc_occurrences(local)
        if len(values) != len(occurrences):
            skipped[f"{kind}_unexpected_wall_clock_cardinality"] += 1
            continue
        for (value, label), start in zip(values, occurrences, strict=True):
            if label is not None and label != start.astimezone(EASTERN).tzname():
                raise ValueError(f"Unexpected {label} ordering for {zone} at {local}")
            if value is None or (kind in ("palIntegrated", "isolf") and value <= 0):
                skipped[f"{kind}_unusable_value"] += 1
                continue
            key = zone, start
            if key in result:
                raise ValueError(f"Duplicate archive row: {kind} {key}")
            result[key] = value


def read_inputs(archive_dir, provenance):
    tables = {kind: {} for kind in KINDS if kind != "lfweather"}
    weather = {}
    skipped = defaultdict(int)
    with provenance.open(newline="") as source:
        for entry in csv.DictReader(source):
            path = archive_dir / entry["filename"]
            if sha256(path) != entry["sha256"]:
                raise ValueError(f"Archive checksum mismatch: {path}")
            kind = archive_kind(path.name)
            for day, modified, rows in zip_csv(path):
                if kind == "lfweather":
                    load_weather(rows, day, modified, weather)
                elif START <= day < STOP:
                    read_day(kind, day, modified, rows, tables[kind], skipped)
    daily_weather = {}
    for day in {key[0] for key in weather}:
        if all((day, station) in weather for station in STATIONS):
            daily_weather[day] = np.mean([weather[day, station] for station in sorted(STATIONS)], axis=0)
    return tables, daily_weather, skipped


def matched_panel(tables, daily_weather):
    keys = sorted(set.intersection(*(set(table) for table in tables.values())))
    forecast = tables["isolf"]
    cutoffs = {
        zone: float(np.quantile([value for (z, _), value in forecast.items() if z == zone], 0.9))
        for zone in ZONE_IDS
    }
    for zone, start in keys:
        local = start.astimezone(EASTERN)
        if local.date() not in daily_weather:
            continue
        key = zone, start
        actual = tables["palIntegrated"][key]
        expected = forecast[key]
        da, rt = tables["damlbmp"][key], tables["rtlbmp"][key]
        low, high = daily_weather[local.date()]
        yield {
            "zone": zone, "ptid": ZONE_IDS[zone],
            "hour_start_utc": start.isoformat(), "hour_start_local": local.isoformat(),
            "actual_mw": actual, "forecast_mw": expected, "surprise_mw": actual - expected,
            "day_ahead_usd_mwh": da, "real_time_usd_mwh": rt, "spread_usd_mwh": rt - da,
            "forecast_low_f": float(low), "forecast_high_f": float(high),
            "high_expected_load": int(expected >= cutoffs[zone]),
        }


def fit_price_model(panel, response_limit=None):
    local = [datetime.fromisoformat(row["hour_start_local"]) for row in panel]
    columns = lambda name: np.asarray([row[name] for row in panel])
    surprise = columns("surprise_mw") / 100
    stress = columns("high_expected_load")
    zone_index = [ZONE_IDS[row["zone"]] - 61752 for row in panel]
    hour_of_week = [stamp.weekday() * 24 + stamp.hour for stamp in local]
    month = [stamp.month - 1 for stamp in local]
    high, low = columns("forecast_high_f"), columns("forecast_low_f")
    x = np.column_stack((
        np.ones(len(panel)), surprise, surprise * stress, stress,
        columns("day_ahead_usd_mwh") / 100, columns("forecast_mw") / 1000,
        (high - 60) / 10, (low - 45) / 10,
        np.maximum(high - 75, 0) / 10, np.maximum(35 - low, 0) / 10,
        np.eye(11)[zone_index, 1:], np.eye(168)[hour_of_week, 1:], np.eye(12)[month, 1:],
    ))
    y = columns("spread_usd_mwh")
    if response_limit is not None:
        y = np.clip(y, -response_limit, response_limit)
    crossprod = x.T @ x
    beta = np.linalg.solve(crossprod, x.T @ y)
    inverse = np.linalg.inv(crossprod)
    errors = y - x @ beta
    weeks = defaultdict(list)
    for index, stamp in enumerate(local):
        day = stamp.date()
        weeks[day - timedelta(days=day.weekday())].append(index)
    scores = np.asarray([x[indices].T @ errors[indices] for indices in weeks.values()])
    g, n, p = len(weeks), len(panel), x.shape[1]
    covariance = (g / (g - 1)) * ((n - 1) / (n - p)) * inverse @ (scores.T @ scores) @ inverse
    critical = t.ppf(0.975, g - 1)
    for name, contrast in (("usual_expected_load", [1, 0]), ("high_expected_load", [1, 1]),
                           ("high_minus_usual", [0, 1])):
        vector = np.zeros(p)
        vector[1:3] = contrast
        slope = float(vector @ beta)
        radius = critical * math.sqrt(vector @ covariance @ vector)
        yield {
            "specification": "raw_spread" if response_limit is None else "spread_capped_at_250",
            "contrast": name, "rows": n, "week_clusters": g, "high_load_rows": int(stress.sum()),
            "slope_usd_mwh_per_100_mw": slope, "lower_95": slope - radius, "upper_95": slope + radius,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/nyiso"))
    args = parser.parse_args()
    provenance = Path("manifests/nyiso_provenance.csv")
    tables, weather, skipped = read_inputs(args.archive_dir, provenance)
    panel = list(matched_panel(tables, weather))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "spread_models.csv", [
        *fit_price_model(panel), *fit_price_model(panel, response_limit=250),
    ])
    with (args.output / "matched_panel.csv.gz").open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as text:
                writer = csv.DictWriter(text, panel[0].keys())
                writer.writeheader()
                writer.writerows(panel)
    manifest = {
        "provenance_sha256": sha256(provenance), "analysis_code_sha256": sha256(Path(__file__)),
        "hour_convention": "NYISO local interval start, normalized to UTC",
        "matched_rows": len(panel), "records_by_product": {key: len(value) for key, value in tables.items()},
        "complete_forecast_weather_days": len(weather), "skipped": skipped,
        "weather_station_ids": sorted(STATIONS),
    }
    (args.output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
