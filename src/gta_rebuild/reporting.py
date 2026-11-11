"""Generate the paper's numbers, tables and standalone exhibits."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .common import ROOT, read_rows

INK, TEAL, BLUE, MUTED, GOLD = "#172a39", "#087d79", "#426b9a", "#56707e", "#b36d22"
OUT = ROOT / "results"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b8c7cd", "savefig.facecolor": "white"})


def rows(name):
    return read_rows(OUT / f"{name}.csv")


def save(figure, name):
    figure.savefig(ROOT / "figures" / f"{name}.png", dpi=230, bbox_inches="tight", pad_inches=.16)
    plt.close(figure)


def intervals(records, names, fields, xlabel, filename):
    fig, ax = plt.subplots(figsize=(8.8, 2.1+.40*len(names)), layout="constrained")
    point, low, high = np.array([[float(r[f]) for f in fields] for r in records]).T
    y = np.arange(len(names))[::-1]
    ax.errorbar(point, y, xerr=[point-low, high-point], fmt="o", color=TEAL, capsize=3, lw=1.7)
    ax.axvline(0, color=MUTED, linestyle="--", lw=1)
    ax.set_yticks(y, names)
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", alpha=.16)
    save(fig, filename)


def mechanism():
    fig, ax = plt.subplots(figsize=(9, 3.3), layout="constrained")
    ax.set_axis_off()
    nodes = {
        "Launch & preload\nschedules": (.13,.53), "Household\ngameplay": (.37,.79),
        "Download &\nnetwork load": (.37,.53), "Cloud & data\ncenter load": (.37,.27),
        "Net zonal demand\nafter substitution": (.64,.53),
        "Real-time price\n& congestion": (.87,.53),
    }
    for name, (x,y) in nodes.items():
        ax.text(x,y,name, transform=ax.transAxes, ha="center", va="center",
                bbox={"boxstyle":"round,pad=.55","facecolor":"#edf4f5","edgecolor":"#b8c7cd"})
    for left,right in (((.225,.55),(.283,.77)),((.225,.53),(.28,.53)),((.225,.51),(.283,.29)),
                       ((.457,.77),(.544,.56)),((.457,.53),(.54,.53)),((.457,.29),(.544,.50)),
                       ((.735,.53),(.786,.53))):
        ax.annotate("", xy=right, xytext=left, xycoords="axes fraction",
                    arrowprops={"arrowstyle":"->","color":MUTED,"lw":1.2})
    ax.text(.65,.13,"Weather, outages and reserves can affect both demand and prices.",
            transform=ax.transAxes, ha="center", fontsize=9, color=MUTED)
    save(fig,"mechanism")


def vintage():
    fig, ax = plt.subplots(figsize=(9, 2.3), layout="constrained")
    ax.set_xlim(-1, 27)
    ax.set_ylim(-1.05, 1.12)
    ax.axis("off")
    ax.hlines(0,0,26,color=MUTED)
    points = [(1,"D−1 05:00\nVirtual bid cutoff",.66),
              (7,"D−1 by 11:00\nDA results posted",-.61),
              (18,"D, H−1\nStudy price forecast",.66),
              (23,"D, H\nDelivery begins",-.61),
              (26,"After H\nRT/load outcomes",.66)]
    for x,label,y in points:
        ax.plot([x,x],[0,y*.68],color=MUTED)
        ax.scatter([x],[0],color=TEAL,s=30,zorder=3)
        ax.text(x,y,label,ha="center",va="center",fontsize=9)
    save(fig,"market_clock")


def power_chart(power, scenarios):
    fig, ax = plt.subplots(figsize=(8.7, 3.5), layout="constrained")
    for duration, color, style in ((1, BLUE, ":"),(4,TEAL,"-"),(8,GOLD,"--")):
        selected = [r for r in power if r["residual_method"] == "month_centered"
                    and r["duration_hours"] == str(duration) and r["weight_pattern"] == "baseline_load"
                    and r["direction"] == "positive" and r["log_weight_noise_sd"] == "0"]
        x,y = ([float(r[field]) for r in selected]
               for field in ("panel_peak_mw","mean_detection_rate"))
        ax.plot(x,y,color=color,ls=style,lw=2,label=f"{duration} local hour{'s' if duration>1 else ''}")
    ax.axhline(.8,color=MUTED,lw=1,ls=":")
    for label in ("illustrative_base","illustrative_upper"):
        amount = float(scenarios[label]["sum_of_local_ba_peaks_mw"])
        ax.axvline(amount, color=MUTED, lw=.9, ls="--")
        ax.text(amount, .18, f"{amount:.0f} MW", rotation=90, va="bottom", ha="right", fontsize=8)
    ax.set(xscale="symlog", xlim=(0, 85000), xlabel="Injected sum of local BA peaks (MW, log-scaled above 2 MW)",
           ylabel="Historical detection rate", ylim=(-.04,1.06))
    ax.legend(frameon=False, loc="upper left")
    save(fig,"synthetic_power")


def load_diagnostics(scores, coverage, weather):
    fig, axes = plt.subplots(1,2,figsize=(9.3,3.2),layout="constrained")
    bas = list(dict.fromkeys(r["ba"] for r in coverage))
    matrix = [[int(r["missing_or_invalid"]) for r in coverage if r["ba"] == ba] for ba in bas]
    a=axes[0]
    img=a.imshow(matrix,aspect="auto",cmap="Blues")
    fig.colorbar(img,ax=a,label="Unavailable hours",shrink=.83)
    a.set(yticks=range(len(bas)),yticklabels=bas,xticks=np.arange(0,12,2),
          xticklabels=["Jan","Mar","May","Jul","Sep","Nov"],title="EIA coverage")
    a=axes[1]
    for ba,color in zip(bas,(TEAL,BLUE,GOLD,"#634c83","#687e36","#a35f77"),strict=True):
        data=[r for r in scores if r["ba"]==ba and r["horizon"]=="1h_before_start"
              and r["model"]=="ridge" and r["group"].startswith("month_")]
        a.plot(range(1,13),[float(r["mase"]) for r in data],color=color,label=ba,marker=".",lw=1.3)
    a.legend(frameon=False,ncol=2,fontsize=8)
    a.set(xlabel="2025 local month",ylabel="MASE",title="Ridge forecast stability",
          xticks=[1,3,5,7,9,11])
    save(fig,"load_diagnostics")
    fig,ax=plt.subplots(figsize=(8.7,3),layout="constrained")
    monthly=[r for r in weather if r["group"]=="month"]
    deltas=[float(r["delta_mase"]) for r in monthly]
    ax.bar(range(1,13),deltas,color=[GOLD if val>0 else TEAL for val in deltas])
    ax.axhline(0,color=MUTED,lw=.8)
    ax.set(xlabel="2025 UTC evaluation month",ylabel="Weather minus load-only MASE",
           xticks=list(range(1,13)))
    save(fig,"weather_diagnostic")


def price_distribution(data):
    zones=[r for r in data if r["zone"]!="all"]
    fig,ax=plt.subplots(figsize=(8.5,3.8),layout="constrained")
    point,lo,hi=np.array([[float(r[field]) for field in ("median","p05","p95")] for r in zones]).T
    y=np.arange(len(zones))[::-1]
    ax.errorbar(point,y,xerr=[point-lo,hi-point],fmt="o",color=BLUE,capsize=2)
    ax.axvline(0,color=MUTED,ls="--",lw=1)
    ax.set(yticks=y,yticklabels=[r["zone"] for r in zones],
           xlabel="Real-time minus day-ahead LBMP (USD/MWh)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0)
    save(fig,"spread_distribution")


def fmt(value,digits):
    return f"{float(value):,.{digits}f}".replace("-",r"\ensuremath{-}")


def table(path, table_rows):
    path.write_text("\n".join(" & ".join(row) + r" \\" for row in table_rows) + "\n" + r"\bottomrule" + "\n")


def main():
    (ROOT / "figures").mkdir(exist_ok=True)
    demand={(r["horizon"],r["challenger"],r["reference"]):r for r in rows("demand_contrasts") if r["block_days"]=="7"}
    market={(r["challenger"],r["reference"]):r for r in rows("market_contrasts") if r["block_days"]=="7"}
    scores=rows("model_scorecard")
    price={r["model"]:r for r in rows("market_scorecard") if r["group"]=="all"}
    predam={r["model"]:r for r in rows("predam_scorecard")}
    predam_effect=next(r for r in rows("predam_contrasts") if r["block_days"]=="7" and r["reference"]=="seasonal_median")
    assoc={(r["surprise_unit"],r["specification"],r["contrast"]):r for r in rows("market_associations")}
    scenarios={r["scenario"]:r for r in rows("physical_scenarios")}
    power=rows("power_analysis")
    thresholds=rows("power_thresholds")
    weather=rows("weather_diagnostics")
    # Audit values were directly checked against the fresh original replay.
    claim={r["claim"]:r["reproduced"] for r in read_rows(ROOT/"audit/claim_checks.csv")
           if not r["claim"].startswith("byte comparison")}
    old_attention = {"delta_mase": claim["ridge_attention vs ridge_load_only point"],
                     "lower_95": claim["ridge_attention vs ridge_load_only lower"],
                     "upper_95": claim["ridge_attention vs ridge_load_only upper"]}
    one="1h_before_start"
    short=demand[one,"ridge","daily_available"]
    four=demand["4h_before_start","ridge","daily_available"]
    day=demand["D-1_local_noon","ridge","daily_available"]
    one_lgb=demand[one,"lightgbm","ridge"]
    weather_base=demand[one,"ridge_weather","ridge"]
    weather_clip=demand[one,"bounded_weather","ridge"]
    lag=market["lgb_lagged_surprise","lgb_market_only"]
    strong=market["lgb_lagged_surprise","seasonal_median"]
    no_lag=market["lgb_market_only","seasonal_median"]
    slopes=[assoc["100 MW",spec,group] for spec in ("raw","clipped_at_250")
            for group in ("usual_expected_load","high_expected_load")]
    threshold=next(r for r in thresholds if (r["residual_method"],r["duration_hours"],r["weight_pattern"],
                   r["log_weight_noise_sd"],r["direction"])==("month_centered","4","baseline_load","0","positive"))
    diagnostics={r["level"]:r for r in weather}
    winter=[r for r in scores if r["horizon"]==one and r["model"]=="ridge" and r["group"]=="all"]
    values={
        "AuditCount":(len(read_rows(ROOT/"audit/claim_checks.csv")),0),
        "ShortN":(short["n"],0),"DayN":(day["n"],0),
        "ShortMW":(-float(short["delta_mae_mw"]),0),
        "ShortGap":(short["delta_mase"],3),"ShortLow":(short["lower_95"],3),"ShortHigh":(short["upper_95"],3),
        "FourGap":(four["delta_mase"],3),"FourLow":(four["lower_95"],3),"FourHigh":(four["upper_95"],3),
        "DayGap":(day["delta_mase"],3),"DayLow":(day["lower_95"],3),"DayHigh":(day["upper_95"],3),
        "WeatherN":(weather_base["n"],0),"WeatherGap":(weather_base["delta_mase"],3),
        "WeatherClip":(weather_clip["delta_mase"],3),"WeatherClipLow":(weather_clip["lower_95"],3),
        "WeatherClipHigh":(weather_clip["upper_95"],3),
        "WeatherJune":(diagnostics["2025-06"]["delta_mase"],2),
        "WeatherOutside":(diagnostics["above_prior_range"]["delta_mase"],2),
        "WeatherOutsideN":(diagnostics["above_prior_range"]["n"],0),
        "WeatherInside":(diagnostics["within_prior_range"]["delta_mase"],3),
        "CoverageLow":(100*min(float(r["coverage_80"]) for r in winter),1),
        "CoverageHigh":(100*max(float(r["coverage_80"]) for r in winter),1),
        "PowerN":(threshold["historical_windows"],0),
        "PowerThreshold":(float(threshold["first_grid_point_at_80pct_mw"])/1000,0),
        "FalsePositive":(100*float(threshold["empirical_false_positive_rate"]),1),
        "BaseShock":(scenarios["illustrative_base"]["sum_of_local_ba_peaks_mw"],0),
        "UpperShock":(scenarios["illustrative_upper"]["sum_of_local_ba_peaks_mw"],0),
        "MarketN":(price["zero"]["n"],0),"ZeroPrice":(price["zero"]["mae"],2),
        "SeasonalPrice":(price["seasonal_median"]["mae"],2),
        "EnrichedPrice":(price["lgb_lagged_surprise"]["mae"],2),
        "MarketLagGap":(lag["delta_mae"],3),"MarketLagLow":(lag["lower_95"],3),
        "MarketLagHigh":(lag["upper_95"],3),"MarketStrongGap":(strong["delta_mae"],2),
        "MarketStrongLow":(strong["lower_95"],2),"MarketStrongHigh":(strong["upper_95"],2),
        "MarketSlopeNormal":(slopes[0]["slope"],2),"MarketSlopeHigh":(slopes[1]["slope"],2),
        "MarketSlopeCapped":(slopes[3]["slope"],2),
        "MarketAssocN":(slopes[0]["rows"],0),
        "OriginalPriceRatio":(float(claim["lagged surprise MAE"])/float(claim["zero spread MAE"]),2),
        "OriginalAttention":(old_attention["delta_mase"],3),
        "PredamModel":(predam["boosted_archive_lags"]["mae_usd_mwh"],2),
        "PredamSeasonal":(predam["seasonal_median"]["mae_usd_mwh"],2),
        "PredamGap":(predam_effect["delta_mae"],2),
        "PredamLow":(predam_effect["lower_95"],2), "PredamHigh":(predam_effect["upper_95"],2),
    }
    (ROOT/"paper/values.tex").write_text("\n".join(
        rf"\newcommand{{\{key}}}{{{fmt(value,digits)}}}" for key,(value,digits) in values.items()
    )+"\n")
    table(ROOT/"paper/price_table.tex", [
        (label, fmt(price[key]["n"],0), fmt(price[key]["mae"],2), fmt(price[key]["rmse"],2),
         fmt(price[key]["mae_when_abs_spread_ge_50"],2))
        for label,key in (("Zero spread","zero"),("Seasonal median","seasonal_median"),
                          ("Clipped ridge","ridge_market_only"),("Clipped ridge + lag","ridge_lagged_surprise"),
                          ("Boosted median","lgb_market_only"),("Boosted median + lag","lgb_lagged_surprise"))
    ])
    table(ROOT/"paper/load_table.tex", [
        (label, fmt(record["n"],0), fmt(record["delta_mase"],3), fmt(record["lower_95"],3),
         fmt(record["upper_95"],3), fmt(record["delta_mae_mw"],0))
        for label,record in (("One hour",short),("Four hours",four),("Prior local noon",day))
    ])
    mechanism()
    vintage()
    power_chart(power,scenarios)
    load_diagnostics(scores,rows("coverage_by_month"),weather)
    price_distribution(rows("spread_distribution"))
    intervals([short,four,day,one_lgb],["Ridge vs. daily, one hour","Ridge vs. daily, four hours",
              "Ridge vs. daily, prior noon","Boosting vs. ridge, one hour"],
              ("delta_mase","lower_95","upper_95"),"Change in mean absolute scaled error","load_intervals")
    intervals([weather_base,weather_clip,old_attention],
              ["NYIS ridge + archived weather","NYIS ridge + bounded weather","Original ridge + Wikipedia"],
              ("delta_mase","lower_95","upper_95"),
              "Change in mean absolute scaled error","ablations")
    intervals([lag,strong,no_lag],["Boosted lag vs. boosted reference","Boosted lag vs. seasonal",
              "Boosted reference vs. seasonal"],("delta_mae","lower_95","upper_95"),
              "Change in spread MAE (USD/MWh)","market_forecasts")
    intervals(slopes,["Usual expected load","High expected load","Usual, capped","High, capped"],
              ("slope","lower_95","upper_95"),"Spread change (USD/MWh per 100 MW surprise)",
              "market_association")


if __name__=="__main__":
    main()
