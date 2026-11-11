#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then
  echo "Usage: bash scripts/reproduce_original.sh /path/to/frozen-inputs" >&2
  exit 2
fi
inputs="$(cd "$1" && pwd)"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
mkdir -p "$scratch/snapshot" "$scratch/replay"
tar -xzf "$root/reference/frozen-original.tar.gz" -C "$scratch/snapshot"
rsync -a --exclude='results' --exclude='figures' --exclude='*.pdf' "$scratch/snapshot/" "$scratch/replay/"
bash "$scratch/replay/scripts/reproduce.sh" "$inputs"
"${GTA_RESEARCH_PYTHON:-python3}" "$root/scripts/audit_original.py" "$scratch/snapshot" "$scratch/replay" "$root/audit"
