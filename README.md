# The GTA Effect — audited research rebuild

The [working paper](paper/main.pdf) and [technical appendix](paper/appendix.pdf) report the historical results and the eligibility limits. The [executive summary](EXECUTIVE_SUMMARY.md) gives the main findings. All rebuilt empirical tests are exploratory. The original confirmatory plan remains timestamped and preserved under `reference/`.

## Reproduce

The verified runtime is Python 3.12 on macOS arm64 with LightGBM's OpenMP runtime, NumPy, SciPy and TeX Live. Install the pinned environment. The historical replay also uses CPU PyTorch. No GPU or API key was needed for the rebuild.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-lock.txt
python scripts/fetch_inputs.py data/raw --user-agent 'YourResearchProject/1.0 (contact)'
bash scripts/reproduce_original.sh data/raw
bash scripts/rebuild.sh data/raw
```

Raw archives and the generated SQLite database are kept in the local research workspace. The expected input layout has `eia930/`, `nyiso/`, `attention/`, and `hrrr/` subdirectories. The [frozen snapshot manifest](audit/frozen_snapshot.csv) and source manifests in `reference/manifests/` identify each input. Pass the location of an existing exact-vintage cache to both scripts if you already have one. The downloader checks hashes and stops if a source now serves revised bytes. Exact replication then requires the frozen cache.

The original replay unpacks [the frozen repository](reference/frozen-original.tar.gz), reruns its pipeline in a temporary directory, and writes the discrepancy ledger. The rebuild runs tests, constructs the SQLite warehouse, fits demand and market models, replays synthetic injections, generates figures and numerical tables, and compiles both PDFs. The workspace keeps original research artifacts and raw copies intact.

## Evidence

| Area | Review files |
|---|---|
| Original reproduction | [Report](audit/reproduction_report.md), [checks](audit/claim_checks.csv), [discrepancies](audit/discrepancy_ledger.csv) |
| Point-in-time evidence | [Vintages](audit/data_vintages.csv), [leakage tests](audit/leakage_checks.md), [data dictionary](docs/data_dictionary.md), [warehouse counts](results/sample_construction.csv) |
| Demand and weather | [Scorecard](results/model_scorecard.csv), [contrasts](results/demand_contrasts.csv), [weather diagnosis](results/weather_diagnostics.csv) |
| Feasibility | [Physical scenarios](results/physical_scenarios.csv), [power results](results/power_analysis.csv), [exposure gate](audit/identification_gate.md) |
| Market | [Scores](results/market_scorecard.csv), [paired contrasts](results/market_contrasts.csv), [pre-DAM scores](results/predam_scorecard.csv), [associations](results/market_associations.csv), [decision feasibility](audit/market_feasibility.md) |
| Changes and inference | [Research decisions](RESEARCH_DECISIONS.md), [testing ledger](audit/testing_ledger.csv) |

## Remaining gates

- Verified actual gameplay unlocks and mature observations are required for the original descriptive event workflow. Use the preserved original launch code and evidence format. The rebuild does not inspect event outcomes.
- Confirmatory exposure analysis requires qualified pre-event platform ownership, sufficient geographic overlap and verified residential-customer mapping. Those data remain unavailable in the reviewed sources.
- Strict original-vintage forecasting requires first-publication and revision histories. The rebuild uses revised EIA snapshots and NYISO archive proxies, with the three-station forecast weather comparison limited to NYIS.
- NYISO virtual bidding requires a pre-DAM information set and eligible positions, costs and clearing records. The 04:55 pre-DAM archive simulation failed to improve on its seasonal median. No actionable backtest was established.

The market study includes robust caps and relative-load scaling. It leaves reserve/outage/congestion vintages unverified. Those gaps limit the economic interpretation. All reported intervals are pointwise exploratory intervals. An external CI workflow is supplied, and local tests are executed in the reproduction command.
