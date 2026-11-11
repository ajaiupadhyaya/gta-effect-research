# Research decisions

| Decision | Classification and reason |
|---|---|
| Preserve the submitted PDF, original code, preregistration and raw checksums before new models | Reproduction audit. All original claims are retained with checked provenance. |
| Use SQLite with keyed interval timestamps and explicit availability fields | Data engineering. NULL publication times prevent a silent strict-vintage classification. |
| Compare one-hour, four-hour and previous-local-noon origins | Exploratory. Each horizon changes lag eligibility and the comparable seasonal baseline. |
| Use pre-2025 validation for load, nested rolling validation for spread, and no new neural runs | Exploratory. The original neural result reproduced. CPU models and seasonal baselines answer the rebuild questions. |
| Use archived station temperatures only in NYIS and document June and feature-support diagnostics | Exploratory. Full point-in-time hourly weather coverage was not available. |
| Simulate local gameplay shocks in whole six-BA historical windows | Exploratory feasibility only. Scenario inputs are hypothetical and the historical fallback is deliberately preload-safe. |
| Estimate NYISO association with training-defined load regimes, MW and percentage surprises, and clipped outcomes | Exploratory. A realized surprise is simultaneous with the RT spread. |
| Compare post-DAM forecast skill against zero and seasonal medians | Exploratory. Forecast issue follows the virtual bid cutoff and original archive vintages remain unverified. |
| Add a separate 04:55 local pre-DAM archive test | Exploratory. Target clearing results and forecasts are excluded. Known earlier archive lags are screened. |
| Withhold primary exposure and actionable P&L claims | Original eligibility rules and verified market timing. No prospective amendments were made. |
