"""Build a provenance-checked SQLite warehouse with explicit archive clocks."""

import argparse
import json
import sqlite3
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from gta_energy.historical import load_archives
from gta_energy.nyiso import EASTERN, KINDS, STATIONS, archive_kind, matched_panel, read_inputs, zip_csv
from gta_energy.pilot import parse_utc

from .common import ROOT, read_rows, sha, stamp, utc, write_rows

REFERENCE = ROOT / "reference"
STUDY = json.loads((REFERENCE / "configs/study.json").read_text())
ZONES = STUDY["pilot"]["balancing_authorities"]

SCHEMA = """
CREATE TABLE eia_load(
    ba TEXT NOT NULL, interval_end_utc INTEGER NOT NULL, mw REAL NOT NULL CHECK (mw > 0),
    first_published_utc INTEGER, vintage_class TEXT NOT NULL,
    PRIMARY KEY (ba, interval_end_utc)
) WITHOUT ROWID;
CREATE TABLE market(
    zone TEXT NOT NULL, interval_start_utc INTEGER NOT NULL, actual_mw REAL NOT NULL,
    forecast_mw REAL NOT NULL, da REAL NOT NULL, rt REAL NOT NULL,
    low_f REAL NOT NULL, high_f REAL NOT NULL,
    load_archive_utc INTEGER NOT NULL, forecast_archive_utc INTEGER NOT NULL,
    da_archive_utc INTEGER NOT NULL, rt_archive_utc INTEGER NOT NULL, weather_archive_utc INTEGER NOT NULL,
    PRIMARY KEY (zone, interval_start_utc)
) WITHOUT ROWID;
CREATE TABLE weather(
    valid_local_day TEXT PRIMARY KEY, low_f REAL NOT NULL, high_f REAL NOT NULL,
    archive_utc INTEGER NOT NULL
) WITHOUT ROWID;
CREATE TABLE attention(
    valid_utc_day TEXT PRIMARY KEY, views INTEGER NOT NULL CHECK (views >= 0),
    first_published_utc INTEGER, vintage_class TEXT NOT NULL
) WITHOUT ROWID;
CREATE TABLE source(
    collection TEXT NOT NULL, filename TEXT NOT NULL, url TEXT NOT NULL,
    retrieved_utc TEXT NOT NULL, sha256 TEXT NOT NULL,
    PRIMARY KEY (collection, filename)
) WITHOUT ROWID;
"""


def local_archive_stamp(value):
    # Choose the later interpretation for an ambiguous local modification time.
    return max(stamp(value.replace(tzinfo=EASTERN, fold=fold)) for fold in (0, 1))


def archive_clocks(paths):
    clocks = {kind: {} for kind in KINDS}
    for path in paths:
        kind = archive_kind(path.name)
        for day, modified, _ in zip_csv(path):
            valid = day
            if kind == "lfweather":
                if modified.date() != day or modified.hour >= 12:
                    continue
                valid += timedelta(days=1)
            key = clocks[kind]
            if valid in key:
                raise ValueError(f"Duplicate archive clock for {kind} {valid}")
            key[valid] = local_archive_stamp(modified)
    return clocks


def eligible(archive_stamp, origin):
    return archive_stamp is not None and archive_stamp <= origin


def build(inputs, db_path, output):
    from gta_energy.attention import read_daily_views

    eia_manifest = REFERENCE / "manifests/historical_load_provenance.csv"
    market_manifest = REFERENCE / "manifests/nyiso_provenance.csv"
    eia_rows, market_rows = read_rows(eia_manifest), read_rows(market_manifest)
    audit_path = REFERENCE / "wikimedia_coverage.json"
    attention_manifest = json.loads(audit_path.read_text())
    attention_path = inputs / "attention/grand_theft_auto_vi.json"
    if sha(attention_path) != attention_manifest["sha256"]:
        raise ValueError("Unexpected Wikimedia archive checksum")
    views = read_daily_views(attention_path)
    loads, coverage = load_archives(
        inputs / "eia930", ZONES, parse_utc(STUDY["historical_data_before_utc"]), eia_manifest,
    )
    tables, weather, excluded = read_inputs(inputs / "nyiso", market_manifest)
    clocks = archive_clocks(inputs / "nyiso" / item["filename"] for item in market_rows)
    market = list(matched_panel(tables, weather))

    db_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = db_path.with_suffix(".new")
    temporary.unlink(missing_ok=True)
    with sqlite3.connect(temporary) as db:
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO eia_load VALUES (?,?,?,NULL,'revised_archive')",
                       ((ba, stamp(t), value) for ba, series in loads.items() for t, value in series.items()))
        db.executemany("INSERT INTO weather VALUES (?,?,?,?)",
                       ((day.isoformat(), *values, clocks["lfweather"][day]) for day, values in sorted(weather.items())))
        db.executemany("INSERT INTO attention VALUES (?,?,NULL,'revised_archive')",
                       ((day.isoformat(), value) for day, value in views.items()))
        source_rows = [(kind, r["filename"], r["url"], r["retrieved_utc"], r["sha256"])
                       for kind, rows in (("eia", eia_rows), ("nyiso", market_rows)) for r in rows]
        source_rows.append(("attention", attention_path.name, attention_manifest["url"],
                            attention_manifest["retrieved_utc"], attention_manifest["sha256"]))
        db.executemany("INSERT INTO source VALUES (?,?,?,?,?)", source_rows)
        for row in market:
            day = datetime.fromisoformat(row["hour_start_local"]).date()
            db.execute("INSERT INTO market VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (row["zone"], stamp(row["hour_start_utc"]), row["actual_mw"],
                        row["forecast_mw"], row["day_ahead_usd_mwh"], row["real_time_usd_mwh"],
                        row["forecast_low_f"], row["forecast_high_f"],
                        *(clocks[kind][day] for kind in KINDS)))
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity check failed")
    temporary.replace(db_path)
    counts = [
        {"source": "EIA-930", "group": ba, "retained": info["valid_hours"],
         "excluded": info["unusable_hours_within_valid_range"], "reason": "unusable or missing hour"}
        for ba, info in coverage["summary"].items()
    ]
    counts.extend({"source": kind, "group": "11 internal NYISO zones", "retained": len(rows),
                   "excluded": "", "reason": "valid product rows before matched intersection"}
                  for kind, rows in tables.items())
    counts.append({"source": "NYISO joined", "group": "11 internal zones", "retained": len(market),
                   "excluded": 8760 * 11 - len(market), "reason": "missing required product or weather"})
    write_rows(output / "sample_construction.csv", counts)
    output.mkdir(parents=True, exist_ok=True)
    (output / "warehouse_manifest.json").write_text(json.dumps({
        "database_sha256": sha(db_path), "eia_coverage": coverage,
        "nyiso_exclusions": excluded, "market_rows": len(market),
        "archive_weather_days": len(weather), "source_count": len(source_rows),
        "strict_eia_first_publication_records": 0, "strict_attention_first_publication_records": 0,
        "newest_eia_interval_utc": utc(max(stamp(t) for series in loads.values() for t in series)).isoformat(),
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--database", type=Path, default=ROOT / "data/processed/research.sqlite")
    args = parser.parse_args()
    build(args.inputs, args.database, ROOT / "results")


if __name__ == "__main__":
    main()
