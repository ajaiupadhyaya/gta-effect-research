"""Verify key dataset, holdout and reported-result invariants after a rebuild."""

import csv
import gzip
import json
import sqlite3
from collections import Counter
from pathlib import Path

from gta_rebuild.common import HOUR, sha, stamp

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def rows(name):
    with (RESULTS / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    manifest = json.loads((RESULTS / "warehouse_manifest.json").read_text())
    database = ROOT / "data/processed/research.sqlite"
    assert sha(database) == manifest["database_sha256"]
    with sqlite3.connect(database) as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert db.execute("SELECT count(*) FROM eia_load WHERE first_published_utc IS NOT NULL").fetchone() == (0,)
        assert db.execute("SELECT count(*) FROM market").fetchone() == (95304,)
        for value in ("2025-11-02T05:00:00+00:00", "2025-11-02T06:00:00+00:00"):
            assert db.execute("SELECT count(*) FROM market WHERE interval_start_utc=?",
                              (stamp(value),)).fetchone() == (11,)
        missing = stamp("2025-03-09T07:00:00+00:00")
        assert db.execute("SELECT count(*) FROM market WHERE interval_start_utc=?",
                          (missing,)).fetchone() == (11,)
    folds = rows("fold_audit.csv")
    assert len(folds) == 216
    assert all(stamp(row["latest_training_label_end_utc"]) + 2*HOUR <= stamp(row["fit_cutoff_utc"])
               for row in folds)
    counts = Counter()
    with gzip.open(RESULTS / "demand_predictions.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            assert int(row["target_end"]) - HOUR > int(row["origin"])
            if row["model"] == "ridge":
                counts[row["horizon"]] += 1
    assert counts == {"1h_before_start": 51843, "4h_before_start": 51843, "D-1_local_noon": 51770}
    assert all(int(r["n"]) == 48631 for r in rows("market_scorecard.csv") if r["group"] == "all")
    assert all(int(r["matched_zone_hours"]) == 48631 for r in rows("predam_scorecard.csv"))
    assert len(rows("panel_placebos.csv")) == 48
    assert not json.loads((ROOT / "audit/identification_status.json").read_text())["actual_gameplay_outcomes_read"]
    assert (ROOT / "audit/discrepancy_ledger.csv").read_text().count("\n") == 1
    print("Verified sample counts, distinct DST hours, fold cutoffs, and frozen event status.")


if __name__ == "__main__":
    main()
