"""Shared UTC, artifact and resampling helpers."""

import csv
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HOUR = 3600
DAY = 24 * HOUR
WEEK = 7 * DAY
SEED = 20261110
ROOT = Path(__file__).resolve().parents[2]


def stamp(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.utcoffset() is None:
        raise ValueError("Timestamp requires a timezone")
    return int(value.timestamp())


def utc(seconds):
    return datetime.fromtimestamp(int(seconds), timezone.utc)


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_rows(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError(f"No rows for {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def bootstrap_delta(times, differences, days=7, draws=1999):
    # Anchor all regions to the same Monday-based UTC calendar blocks.
    ids = (np.asarray(times, dtype=np.int64) + 3 * DAY) // (days * DAY)
    _, index = np.unique(ids, return_inverse=True)
    counts = np.bincount(index)
    sums = np.bincount(index, weights=differences)
    sampled = np.random.default_rng(SEED).integers(0, len(counts), (draws, len(counts)))
    estimates = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
    return float(np.mean(differences)), *map(float, np.quantile(estimates, [.025, .975])), len(counts)
