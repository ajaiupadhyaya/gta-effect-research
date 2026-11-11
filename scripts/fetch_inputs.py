"""Retrieve exact input vintages where they remain available at the source."""

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference"


def manifest():
    for label, name in (("eia930", "historical_load_provenance"), ("nyiso", "nyiso_provenance")):
        with (REF / "manifests" / f"{name}.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                yield label, row
    attention = json.loads((REF / "wikimedia_coverage.json").read_text())
    yield "attention", {"filename": "grand_theft_auto_vi.json", **attention}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def retrieve(target, row, user_agent):
    if target.exists():
        if digest(target) != row["sha256"]:
            raise ValueError(f"Existing file differs from the frozen vintage: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    request = Request(row["url"], headers={"User-Agent": user_agent})
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with urlopen(request, timeout=60) as response:
                shutil.copyfileobj(response, stream)
            stream.flush()
            if digest(temporary) != row["sha256"]:
                raise ValueError(f"Source now serves a different vintage: {row['filename']}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--user-agent", required=True)
    args = parser.parse_args()
    for label, row in manifest():
        retrieve(args.directory / label / row["filename"], row, args.user_agent)
    shutil.copytree(REF / "hrrr", args.directory / "hrrr", dirs_exist_ok=True)
