import math
import sqlite3
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from gta_energy.nyiso import utc_occurrences
from gta_rebuild.common import DAY, HOUR, bootstrap_delta, read_rows, stamp
from gta_rebuild.demand import load_lag, origin, regularized, weather_at
from gta_rebuild.power import finite_cutoff
from gta_rebuild.identification import review
from gta_rebuild.markets import feature_rows
from gta_rebuild.predam import bid_origin, features
from gta_rebuild.warehouse import SCHEMA, eligible


class TimingTests(unittest.TestCase):
    def test_late_publication_is_excluded(self):
        self.assertFalse(eligible(None, 100))
        self.assertFalse(eligible(101, 100))
        self.assertTrue(eligible(100, 100))
        self.assertTrue(math.isnan(weather_at({"2025-01-01": (12, 23, 101)},
                                              datetime(2025, 1, 1).date(), 100)[0]))

    def test_origin_and_lag_are_horizon_specific(self):
        end = stamp("2025-07-08T23:00:00+00:00")
        zone = ZoneInfo("America/New_York")
        one, four, day = (origin(end, zone, horizon) for horizon in (
            "1h_before_start", "4h_before_start", "D-1_local_noon"))
        self.assertEqual(one-four, 3*HOUR)
        self.assertEqual(day, stamp("2025-07-07T16:00:00+00:00"))
        t = end-4*HOUR
        self.assertEqual(load_lag({t: 30}, t, one), 30)
        self.assertTrue(math.isnan(load_lag({t: 30}, t, four)))

    def test_dst_spring_and_fall(self):
        self.assertEqual(utc_occurrences(datetime(2025, 3, 9, 2)), [])
        fold = utc_occurrences(datetime(2025, 11, 2, 1))
        self.assertEqual(len(fold), 2)
        self.assertEqual(stamp(fold[1])-stamp(fold[0]), HOUR)

    def test_future_test_extreme_cannot_change_a_prediction(self):
        x = np.array([[0.], [1.], [2.], [3.]])
        labels = np.array([2., 4., 6., 8.])
        normal = regularized(x, labels, np.array([[4.]]), 10)
        adversarial = regularized(x, labels, np.array([[4.], [1e9]]), 10)
        self.assertEqual(normal[0], adversarial[0])

    def test_bootstrap_samples_all_regions_together(self):
        times = [0, 0, 7*DAY, 7*DAY]
        avg, low, high, blocks = bootstrap_delta(times, [100, -100, -50, 50])
        self.assertEqual((avg, low, high, blocks), (0, 0, 0, 2))

    def test_power_threshold_requires_enough_calibration(self):
        self.assertTrue(np.isinf(finite_cutoff(np.arange(18))))
        self.assertEqual(finite_cutoff(np.arange(39)), 37)


    def test_price_drops_late_inputs_and_current_realization(self):
        current = stamp("2025-07-10T18:00:00+00:00")
        record = {"zone": "N.Y.C.", "interval_start_utc": current, "forecast_mw": 400,
                  "actual_mw": 900, "da": 20, "rt": 1000, "low_f": 60, "high_f": 80,
                  "forecast_archive_utc": current-2*HOUR, "da_archive_utc": current-2*HOUR,
                  "weather_archive_utc": current-2*HOUR, "load_archive_utc": current+HOUR}
        row = feature_rows([record])[0]
        self.assertNotIn(record["actual_mw"], row[2])
        self.assertNotIn(record["rt"], row[2])
        self.assertTrue(all(math.isnan(v) for v in row[2][-4:]))
        self.assertEqual(feature_rows([{**record, "da_archive_utc": current}]), [])

    def test_pre_dam_origin_and_feature_trap(self):
        start = stamp("2025-07-10T18:00:00+00:00")
        issued = bid_origin(start)
        self.assertEqual(issued, stamp("2025-07-09T08:55:00+00:00"))
        base = {"zone": "N.Y.C.", "interval_start_utc": start, "da": 43210}
        stale = {"da": 20, "rt": 55, "da_archive_utc": issued-100, "rt_archive_utc": issued+1,
                 "actual_mw": 100, "forecast_mw": 90, "load_archive_utc": issued-100,
                 "forecast_archive_utc": issued-500}
        row = features(base, {("N.Y.C.", start-48*HOUR): stale})
        self.assertNotIn(base["da"], row)
        self.assertTrue(math.isnan(row[5]))
        self.assertEqual(row[6], 10)

    def test_missing_exposure_withholds_confirmatory_route(self):
        result = review({"gameplay_rollout_verified": True, "mature_hourly_outcomes_available": True})
        self.assertTrue(result["descriptive_ready"])
        self.assertFalse(result["confirmatory_data_ready"])
        self.assertIn("two_independent_pre_event_waves", result["unmet_requirements"])


class WarehouseTests(unittest.TestCase):
    def test_unique_interval_and_explicit_unknown_publication(self):
        with sqlite3.connect(":memory:") as db:
            db.executescript(SCHEMA)
            db.execute("INSERT INTO eia_load VALUES ('NYIS', 0, 5, NULL, 'revised_archive')")
            self.assertIsNone(db.execute("SELECT first_published_utc FROM eia_load").fetchone()[0])
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("INSERT INTO eia_load VALUES ('NYIS', 0, 6, NULL, 'revised_archive')")

    def test_missing_artifact_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                read_rows(Path(directory) / "unavailable.csv")
