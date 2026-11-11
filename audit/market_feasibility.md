# NYISO decision and feasibility audit

NYISO's scheduling manual, section 2.2, places the normal day-ahead bid cutoff at 05:00 local on the day before delivery. Day-ahead schedules and clearing prices are posted by 11:00. Virtual supply and virtual load are zonal day-ahead bids with an offsetting real-time settlement. A forecast issued one hour before delivery that uses the target's cleared day-ahead price comes after the virtual-bid decision. [NYISO Day-Ahead Scheduling Manual](https://www.nyiso.com/documents/20142/2923301/dayahd_schd_mnl.pdf/0024bc71-4dd9-fa80-a816-f9f3e26ea53a) · [NYISO virtual trading inputs](https://www.nyiso.com/documents/20142/25467833/Inputs-Used-to-Determine-Schedules-and-Clearing-Prices.pdf/ef1cf305-0676-7714-0aa0-0eaa2177a53a)

| Input | Normal pre-DAM decision | One hour before delivery |
|---|---|---|
| Calendar and known target zone | Eligible | Eligible |
| Target cleared day-ahead LBMP | Excluded | Archive posting proxy, check vintage |
| Target archived P-7 load forecast | File timestamp usually after gate. Excluded from pre-DAM experiment. | Archive posting proxy, check vintage |
| Prior-day P-7A temperature forecast | File timestamp usually after gate. Excluded from pre-DAM experiment. | Prior-day archive posting proxy |
| Current target realized load, congestion and RT LBMP | Excluded | Excluded |
| Lagged market outcomes and load errors | Check archived file times plus buffer | Check archived file times plus buffer |

The study has no participant eligibility, bid acceptance, credit, fee, slippage or executable product data for the tested post-DAM clock. No actionable backtest established. The separate 04:55 local archive simulation excludes the target DA price and uses only the calendar and archived historical lags. It did not improve on its seasonal median. It does not verify original publication times or establish position construction. [Pre-DAM scores](../results/predam_scorecard.csv) Historical real-time minus day-ahead price is a forecasting target and an explanatory outcome. [NYISO credit and virtual trading](https://www.nyiso.com/documents/20142/41887799/Virtual-Trading.pdf/c766a104-b191-80f7-53dc-9104e05a9d99)
