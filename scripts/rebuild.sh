#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then
  echo "Usage: bash scripts/rebuild.sh /path/to/frozen-inputs" >&2
  exit 2
fi
inputs="$(cd "$1" && pwd)"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
python_bin="${GTA_RESEARCH_PYTHON:-python3}"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
export MPLCONFIGDIR="$scratch/mpl"
export PYTHONPATH="$root/src:$root/reference"
"$python_bin" -m unittest discover -s tests -v
"$python_bin" -m gta_rebuild.identification
"$python_bin" -m gta_rebuild.warehouse "$inputs"
"$python_bin" -m gta_rebuild.demand
"$python_bin" -m gta_rebuild.power
"$python_bin" -m gta_rebuild.markets
"$python_bin" -m gta_rebuild.predam
"$python_bin" -m gta_rebuild.diagnostics "$inputs"
"$python_bin" scripts/check_results.py
"$python_bin" -m gta_rebuild.reporting
(
  cd paper
  for file in main appendix; do
    latexmk -pdf -halt-on-error -interaction=nonstopmode -outdir="$scratch" "$file.tex"
    cp "$scratch/$file.pdf" "$file.pdf"
  done
)
