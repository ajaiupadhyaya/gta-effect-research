# Data and timing dictionary

All SQLite UTC times are integer Unix seconds. Missing first publication times are SQL NULL. Every canonical table has a unique key. Raw sources are separately cached and checked against the frozen source manifests.

| Relation | Key and interval | Values and units | Timing and quality |
|---|---|---|---|
| `eia_load` | BA × UTC hour end | Time-weighted mean MW | Revised historical archive. First publication unknown. Interval start is end minus 3,600 seconds. |
| `market` | NYISO internal zone × UTC hour start | Actual/forecast MW, DA/RT USD/MWh, max/min °F | One-to-one join. Archive clocks for load, forecast, DA, RT and weather. Local timestamp converted with EST/EDT. |
| `weather` | Valid local date | Mean of ALB, BUF and LGA max/min °F | Prior-day morning P-7A file marker. Unweighted stations. |
| `attention` | UTC calendar date | User-agent English Wikipedia daily article views | Snapshot retrieved later. First publication and BA geography unknown. |
| `source` | Collection × filename | Source URL, retrieval UTC and SHA-256 | Exact frozen extracts. |

Use [warehouse coverage and quality](../results/warehouse_manifest.json), [sample construction](../results/sample_construction.csv), [model exclusions](../audit/model_exclusions.csv), and [data vintages](../audit/data_vintages.csv) for denominators and eligibility. EIA data are reusable with attribution. Wikimedia Analytics API data are CC0. NYISO files are publicly downloadable through MIS. No independent redistribution license for the raw NYISO archives was established. The release schedules, operator manuals and manufacturer measurements are cited as evidence. [EIA reuse](https://www.eia.gov/about/copyrights_reuse.php) · [Wikimedia access policy](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/documentation/access-policy.html) · [NYISO Market Participants User's Guide](https://www.nyiso.com/documents/20142/3625950/mpug.pdf)
