"""Compare a fresh frozen replay with the submitted paper's numeric claims."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def csv_data(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    expected, actual = args.snapshot, args.replay
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    checks = []

    def numeric(name, want, got, source, digits):
        shown = f"{float(got):.{digits}f}"
        checks.append([name, str(want), shown, source, "match" if shown == str(want) else "discrepancy"])

    def interval(name, row, estimate, want, source, digits=3):
        for label, key, value in zip(("point", "lower", "upper"),
                                     (estimate, "lower_95", "upper_95"), want, strict=True):
            numeric(f"{name} {label}", value, row[key], source, digits)

    path = "results/historical/paired_intervals.csv"
    pooled = {(r["challenger"], r["reference"]): r for r in csv_data(actual / path)
              if r["group"] == "all_authorities_scaled"}
    for pair, value in ((("ridge", "prior_day"), ("-0.127", "-0.156", "-0.099")),
                        (("lightgbm", "prior_day"), ("-0.099", "-0.130", "-0.065")),
                        (("lightgbm", "ridge"), ("0.028", "-0.008", "0.069"))):
        interval(" vs ".join(pair), pooled[pair], "challenger_minus_reference", value, path)
    ridge = pooled["ridge", "prior_day"]
    numeric("matched BA hours", 51745, ridge["paired_hours"], path, 0)
    numeric("ridge reduction percent", "19.7", -float(ridge["relative_change_percent"]), path, 1)
    numeric("LightGBM reduction percent", "15.4",
            -float(pooled["lightgbm", "prior_day"]["relative_change_percent"]), path, 1)

    path = "results/attention_models/paired_intervals.csv"
    comparisons = {(r["challenger"], r["reference"]): r for r in csv_data(actual / path)}
    for pair, value in ((("mlp_load_only", "ridge_load_only"), ("0.006", "-0.028", "0.042")),
                        (("ridge_attention", "ridge_load_only"), ("0.006", "0.002", "0.011")),
                        (("mlp_attention", "mlp_load_only"), ("-0.003", "-0.015", "0.010"))):
        interval(" vs ".join(pair), comparisons[pair], "difference_mase", value, path)
    path = "results/weather/nyis_weather_comparison.json"
    weather = json.loads((actual / path).read_text())
    numeric("NYIS weather hours", 8700, weather["paired_hours"], path, 0)
    interval("NYIS weather", weather, "weather_minus_load_only_mase",
             ("0.112", "0.013", "0.240"), path)
    path = "results/launch/placebo_daily.csv"
    errors = [float(r["percent_of_forecast"]) for r in csv_data(actual / path)
              if r["percent_of_forecast"]]
    numeric("complete fallback placebos", 144, len(errors), path, 0)
    numeric("fallback placebo minimum", "-21.1", min(errors), path, 1)
    numeric("fallback placebo maximum", "19.9", max(errors), path, 1)
    path = "results/nyiso/spread_models.csv"
    prices = {(r["specification"], r["contrast"]): r for r in csv_data(actual / path)}
    numeric("NYISO historical hours", 95304, prices["raw_spread", "usual_expected_load"]["rows"], path, 0)
    for pair, value in ((("raw_spread", "usual_expected_load"), "4.22"),
                        (("raw_spread", "high_expected_load"), "12.55"),
                        (("spread_capped_at_250", "high_expected_load"), "7.35")):
        numeric(" ".join(pair), value, prices[pair]["slope_usd_mwh_per_100_mw"], path, 2)
    path = "results/nyiso/spread_forecast_scores.csv"
    scores = {r["model"]: r for r in csv_data(actual / path)}
    numeric("lagged surprise MAE", "40.23", scores["ridge_lagged_load_surprises"]["mae_usd_mwh"], path, 2)
    numeric("zero spread MAE", "13.87", scores["zero_spread"]["mae_usd_mwh"], path, 2)
    path = "results/nyiso/spread_forecast_comparison.json"
    spread = json.loads((actual / path).read_text())
    numeric("predictive price matched hours", 48576, spread["paired_hours"], path, 0)
    interval("incremental lagged surprise", spread, "lagged_surprise_minus_reference_mae_usd_mwh",
             ("-0.32", "-0.75", "0.13"), path, 2)

    checked_files = [expected / "paper/values.tex", expected / "paper/forecast_table.tex"]
    checked_files.extend((expected / "figures").glob("*.png"))
    for folder in ("historical", "attention_models", "launch", "nyiso"):
        checked_files.extend((expected / "results" / folder).glob("*"))
    for file in sorted(checked_files):
        path = file.relative_to(expected)
        rebuilt = actual / path
        match = rebuilt.is_file() and digest(file) == digest(rebuilt)
        checks.append([f"byte comparison: {path}", digest(file), digest(rebuilt) if rebuilt.is_file() else "",
                       str(path), "match" if match else "discrepancy"])

    header = ("claim", "expected", "reproduced", "artifact", "status")
    for filename, rows in (("claim_checks.csv", checks),
                           ("discrepancy_ledger.csv", [r for r in checks if r[-1] != "match"])):
        with (out / filename).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
    problems = sum(r[-1] != "match" for r in checks)
    print(f"{len(checks)} checks, {problems} discrepancies")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
