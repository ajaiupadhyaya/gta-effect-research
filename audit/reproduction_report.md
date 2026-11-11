# Frozen reproduction

The submitted seven-page PDF and the original project PDF have identical SHA-256 `8ba7c2bf7f97d4491d3b9e80395a8a1f62de47cdfb5556bff9b83a4c1380bf61`. A separate frozen copy preserves the repository, paper, raw inputs, manifests, and original preregistration. [Snapshot file hashes](frozen_snapshot.csv)

The original entry point ran in an isolated copy with the pinned Python 3.12.12 environment and copied raw inputs. Thirteen original tests passed. The audit checked 38 printed numeric values and 23 artifact hashes, including every headline result in the rebuild brief, both generated TeX number tables, all original figures and the four principal result folders. All 61 checks matched. The regenerated PDF had seven pages. PDF serialization metadata can differ by build. [Claim checks](claim_checks.csv) · [Discrepancy ledger](discrepancy_ledger.csv)

The match establishes reproducibility under the original assumptions. It leaves the following methodological findings open:

- EIA lag cutoffs enforce elapsed time but the published archive does not identify which revision was visible at the simulated origin.
- The original high-expected-load threshold uses the full sample and is suitable only for describing that sample. The rebuild estimates thresholds on prior observations.
- The original price forecast was issued after the day-ahead bid deadline. Its realized-price spread association and its predictive score concern distinct targets.
- The original spread comparison gives an enriched MAE of $40.23/MWh versus $13.87/MWh for zero, a 2.90-fold error ratio. The incremental lagged-load contrast against the other fitted model does not establish value over zero.
