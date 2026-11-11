"""Build paper values and standalone figures from saved research results."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, TEAL, BLUE, GRAY = "#122332", "#087e80", "#38669a", "#526674"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.labelcolor": INK,
    "axes.titlecolor": INK, "text.color": INK, "xtick.color": GRAY, "ytick.color": GRAY,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c0ccd3",
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def csv_rows(path):
    with Path(path).open(newline="") as source:
        return list(csv.DictReader(source))


def save(fig, name):
    fig.savefig(Path("figures") / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)


def forest(rows, fields, labels, name, xlabel):
    fig, ax = plt.subplots(figsize=(8, 2 + .42 * len(rows)), layout="constrained")
    point, low, high = np.asarray([[float(row[field]) for field in fields] for row in rows]).T
    positions = np.arange(len(rows))[::-1]
    ax.errorbar(point, positions, xerr=[point - low, high - point], fmt="o",
                color=TEAL, capsize=4, markersize=6, linewidth=1.7)
    ax.axvline(0, color=GRAY, linestyle="--", linewidth=1, zorder=0)
    ax.set_yticks(positions, labels)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color="#e0e8ed", alpha=.65)
    ax.spines["left"].set_visible(False)
    save(fig, name)


def schematic():
    fig, ax = plt.subplots(figsize=(9, 2.6), layout="constrained")
    ax.set_axis_off()
    blocks = [
        (.15, "Historical inputs\nEIA load, NYISO prices\nweather and attention", "#edf5f6"),
        (.50, "Historical evaluation\nRolling forecasts,\nplacebos and price models", "#eaf0f7"),
        (.85, "Launch analysis\nRelease verification\nand exposure eligibility", "#f3f4f5"),
    ]
    for x, label, color in blocks:
        ax.text(x, .5, label, transform=ax.transAxes, ha="center", va="center",
                fontsize=11, linespacing=1.55,
                bbox={"boxstyle": "round,pad=0.75", "facecolor": color, "edgecolor": "#c0ccd3"})
    for start, end in ((.278, .367), (.634, .720)):
        ax.annotate("", xy=(end, .5), xytext=(start, .5), xycoords="axes fraction",
                    arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 1.5})
    save(fig, "study_design")


def placebo_figures(daily, hourly):
    errors = np.asarray([float(row["percent_of_forecast"]) for row in daily
                         if row["percent_of_forecast"]])
    fig, ax = plt.subplots(figsize=(8, 3.3), layout="constrained")
    lower = 2 * np.floor(errors.min() / 2)
    upper = 2 * np.ceil(errors.max() / 2)
    ax.hist(errors, bins=np.arange(lower, upper + 2, 2), color=BLUE, edgecolor="white")
    ax.axvline(0, color=INK, linestyle="--", linewidth=1)
    ax.set(xlabel="24-hour error (% of forecast)", ylabel="Historical windows")
    save(fig, "placebo_distribution")

    example = [row for row in hourly if row["ba"] == "NYIS" and row["date_local"] == "2025-11-06"]
    assert len(example) == 24 and all(row["error_mw"] for row in example)
    fig, ax = plt.subplots(figsize=(8, 3.3), layout="constrained")
    hours = [int(row["operating_hour"]) for row in example]
    ax.plot(hours, [float(row["actual_mw"]) / 1000 for row in example], color=TEAL,
            linewidth=2, label="Observed demand")
    ax.plot(hours, [float(row["forecast_mw"]) / 1000 for row in example], color=BLUE,
            linestyle="--", linewidth=2, label="Pre-window forecast")
    ax.legend(frameon=False, loc="upper left")
    ax.set(xlabel="Local hour beginning", ylabel="NYIS demand (GW)", xticks=[0, 4, 8, 12, 16, 20, 23])
    ax.grid(axis="y", color="#e0e8ed", alpha=.65)
    save(fig, "historical_counterfactual")
    return len(errors), errors.min(), errors.max()


def tex_number(value, digits=2):
    return f"{float(value):,.{digits}f}".replace("-", r"\ensuremath{-}")


def main():
    Path("figures").mkdir(exist_ok=True)
    historical = csv_rows("results/historical/paired_intervals.csv")
    attention = csv_rows("results/attention_models/paired_intervals.csv")
    prices = csv_rows("results/nyiso/spread_models.csv")
    spread_models = {row["model"]: row for row in csv_rows("results/nyiso/spread_forecast_scores.csv")}
    spread_test = json.loads(Path("results/nyiso/spread_forecast_comparison.json").read_text())
    placebo_daily = csv_rows("results/launch/placebo_daily.csv")
    placebo_hourly = csv_rows("results/launch/placebo_hourly.csv")
    weather = json.loads(Path("results/weather/nyis_weather_comparison.json").read_text())
    schematic()
    placebo_count, low, high = placebo_figures(placebo_daily, placebo_hourly)
    forest([attention[index] for index in (0, 1, 2, 3, 4)],
           ("difference_mase", "lower_95", "upper_95"),
           ("Neural vs. ridge", "Ridge + attention", "Ridge + shuffled attention",
            "Neural + attention", "Neural + shuffled attention"), "forecast_ablations",
           "Change in scaled absolute error (lower is better)")
    forest([prices[index] for index in (0, 1, 3, 4)],
           ("slope_usd_mwh_per_100_mw", "lower_95", "upper_95"),
           ("Usual expected load", "High expected load", "Usual, spread capped", "High, spread capped"),
           "price_associations", "Spread change (USD/MWh per 100 MW surprise)")
    pooled = {(row["challenger"], row["reference"]): row for row in historical
              if row["group"] == "all_authorities_scaled"}
    ridge = pooled["ridge", "prior_day"]
    boosting = pooled["lightgbm", "prior_day"]
    neural = attention[0]
    ridge_attention, neural_attention = attention[1], attention[3]
    values = {
        "MatchedHours": (ridge["paired_hours"], 0),
        "RidgeGain": (-float(ridge["relative_change_percent"]), 1),
        "BoostGain": (-float(boosting["relative_change_percent"]), 1),
        "NeuralDiff": (neural["difference_mase"], 3),
        "NeuralLow": (neural["lower_95"], 3), "NeuralHigh": (neural["upper_95"], 3),
        "AttentionRidgeDiff": (ridge_attention["difference_mase"], 3),
        "AttentionRidgeLow": (ridge_attention["lower_95"], 3),
        "AttentionRidgeHigh": (ridge_attention["upper_95"], 3),
        "AttentionNeuralDiff": (neural_attention["difference_mase"], 3),
        "AttentionNeuralLow": (neural_attention["lower_95"], 3),
        "AttentionNeuralHigh": (neural_attention["upper_95"], 3),
        "WeatherHours": (weather["paired_hours"], 0),
        "WeatherDiff": (weather["weather_minus_load_only_mase"], 3),
        "WeatherLow": (weather["lower_95"], 3), "WeatherHigh": (weather["upper_95"], 3),
        "PlaceboCount": (placebo_count, 0), "PlaceboLow": (low, 1), "PlaceboHigh": (high, 1),
        "PriceHours": (prices[0]["rows"], 0), "PriceUsual": (prices[0]["slope_usd_mwh_per_100_mw"], 2),
        "PriceHigh": (prices[1]["slope_usd_mwh_per_100_mw"], 2),
        "PriceCappedHigh": (prices[4]["slope_usd_mwh_per_100_mw"], 2),
        "SpreadTestHours": (spread_test["paired_hours"], 0),
        "SpreadTestDiff": (spread_test["lagged_surprise_minus_reference_mae_usd_mwh"], 2),
        "SpreadTestLow": (spread_test["lower_95"], 2), "SpreadTestHigh": (spread_test["upper_95"], 2),
        "SpreadZeroMAE": (spread_models["zero_spread"]["mae_usd_mwh"], 2),
        "SpreadEnrichedMAE": (spread_models["ridge_lagged_load_surprises"]["mae_usd_mwh"], 2),
    }
    commands = [rf"\newcommand{{\{name}}}{{{tex_number(value, digits)}}}"
                for name, (value, digits) in values.items()]
    Path("paper/values.tex").write_text("\n".join(commands) + "\n")
    results = [("Ridge vs. prior day", ridge), ("LightGBM vs. prior day", boosting),
               ("LightGBM vs. ridge", pooled["lightgbm", "ridge"])]
    table = [
        " & ".join([label, *(tex_number(row[field], 3) for field in
                             ("challenger_minus_reference", "lower_95", "upper_95"))]) + r" \\"
        for label, row in results
    ]
    Path("paper/forecast_table.tex").write_text("\n".join([*table, r"\bottomrule"]) + "\n")


if __name__ == "__main__":
    main()
