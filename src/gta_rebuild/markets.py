"""Archive-clock price benchmarks and exploratory contemporaneous sensitivity."""

import argparse
import sqlite3
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from gta_energy.nyiso import EASTERN, ZONE_IDS
from scipy.stats import t

from .common import DAY, HOUR, ROOT, bootstrap_delta, stamp, utc, write_rows
from .demand import boosted, regularized
from .warehouse import eligible

MONTHS = range(7, 13)
THRESHOLD = 50


def markets(db):
    db.row_factory = sqlite3.Row
    return [dict(r) for r in db.execute("SELECT * FROM market ORDER BY interval_start_utc, zone")]


def feature_rows(panel):
    lookup = {(r["zone"], r["interval_start_utc"]): r for r in panel}
    rows = []
    for row in panel:
        end = row["interval_start_utc"]
        issue = end - HOUR
        if not all(eligible(row[name], issue) for name in
                   ("forecast_archive_utc", "da_archive_utc", "weather_archive_utc")):
            continue
        zone = row["zone"]
        local = utc(end).astimezone(EASTERN)
        calendar = [ZONE_IDS[zone]-61752, local.hour, local.weekday(), int(local.weekday() >= 5),
                    np.sin(2*np.pi*local.month/12), np.cos(2*np.pi*local.month/12)]
        predictors = [row["da"], row["forecast_mw"], row["low_f"], row["high_f"], *calendar]
        for lag in (4, 24, 48, 168):
            old = lookup.get((zone, end - lag * HOUR))
            if old and eligible(max(old["load_archive_utc"], old["forecast_archive_utc"]), issue):
                predictors.append(old["actual_mw"] - old["forecast_mw"])
            else:
                predictors.append(np.nan)
        rows.append((row, local, predictors))
    return rows


def points_and_spikes(x_fit, y_fit, x_test, best):
    median = boosted(x_fit, y_fit, x_test, best, "quantile", .5)
    low = boosted(x_fit, y_fit, x_test, best, "quantile", .1)
    high = boosted(x_fit, y_fit, x_test, best, "quantile", .9)
    probability = boosted(x_fit, (abs(y_fit) >= THRESHOLD).astype(float), x_test, best, "binary")
    return median, np.minimum(low, high), np.maximum(low, high), probability


def forecasts(panel):
    sample = feature_rows(panel)
    times = np.array([r["interval_start_utc"] for r, _, _ in sample])
    truth = np.array([r["rt"] - r["da"] for r, _, _ in sample])
    publish = np.array([r["rt_archive_utc"] for r, _, _ in sample])
    feature = np.asarray([x for _, _, x in sample])
    for month in MONTHS:
        start = stamp(f"2025-{month:02d}-01T00:00:00+00:00")
        stop = stamp(f"2025-{month+1:02d}-01T00:00:00+00:00") if month < 12 else stamp("2026-01-01T05:00:00+00:00")
        test = (times >= start) & (times < stop)
        fit = (times >= start-120*DAY) & (times < start-HOUR) & (publish <= start-HOUR)
        validation_start = start-21*DAY
        inner_fit = fit & (times < validation_start-HOUR) & (publish <= validation_start-HOUR)
        validation = fit & (times >= validation_start)
        past = defaultdict(list)
        for i in np.flatnonzero(fit):
            r, local, _ = sample[i]
            past[r["zone"], local.hour, local.weekday() >= 5].append(truth[i])
        seasonal = {key: (np.quantile(values, [.5, .1, .9]), np.mean(abs(np.asarray(values)) >= THRESHOLD))
                    for key, values in past.items()}
        zone_cuts = {}
        for zone in ZONE_IDS:
            train_expected = [sample[i][0]["forecast_mw"] for i in np.flatnonzero(fit)
                              if sample[i][0]["zone"] == zone]
            zone_cuts[zone] = np.quantile(train_expected, .9)
        fitted = {}
        for name, x in (("market_only", feature[:, :-4]), ("lagged_surprise", feature)):
            options = (45, 100)
            errors = [np.mean(abs(truth[validation] -
                                  boosted(x[inner_fit], truth[inner_fit], x[validation], k)))
                      for k in options]
            rounds = options[np.argmin(errors)]
            fitted["lgb_" + name] = points_and_spikes(x[fit], truth[fit], x[test], rounds)
            clipped = np.clip(truth[fit], *np.quantile(truth[fit], [.01, .99]))
            ridge = regularized(x[fit], clipped, x[test], 100)
            fitted["ridge_" + name] = (ridge, None, None, None)
        for j, i in enumerate(np.flatnonzero(test)):
            r, local, _ = sample[i]
            y = truth[i]
            condition = r["forecast_mw"] >= zone_cuts[r["zone"]]
            values, probability = seasonal[r["zone"], local.hour, local.weekday() >= 5]
            base = {"zone": r["zone"], "time": times[i], "actual": y, "local_hour": local.hour,
                    "month": local.month, "expected_regime": "high" if condition else "usual"}
            yield {**base, "model": "zero", "prediction": 0., "lower": "", "upper": "", "spike_prob": ""}
            yield {**base, "model": "seasonal_median", "prediction": values[0], "lower": values[1],
                   "upper": values[2], "spike_prob": probability}
            for name, outputs in fitted.items():
                center, lo, hi, p = (x[j] if x is not None else "" for x in outputs)
                yield {**base, "model": name, "prediction": center, "lower": lo, "upper": hi, "spike_prob": p}


def metrics(predictions):
    groups = defaultdict(list)
    for row in predictions:
        for group in ("all", f"zone_{row['zone']}", f"hour_{row['local_hour']:02}",
                      f"month_{row['month']:02}", row["expected_regime"]):
            groups[row["model"], group].append(row)
    for (name, group), rows in sorted(groups.items()):
        actual, predicted = (np.asarray([r[field] for r in rows]) for field in ("actual", "prediction"))
        error = abs(actual - predicted)
        spike = abs(actual) >= THRESHOLD
        lo = hi = coverage = pinball = precision = recall = brier = ""
        if rows[0]["spike_prob"] != "":
            lo, hi, probability = (np.asarray([r[f] for r in rows]) for f in ("lower", "upper", "spike_prob"))
            alarm = probability >= .2
            true = np.sum(alarm & spike)
            precision = true / alarm.sum() if alarm.any() else ""
            recall = true / spike.sum() if spike.any() else ""
            brier = np.mean((probability - spike)**2)
            coverage = np.mean((actual >= lo) & (actual <= hi))
            pinball = np.mean(np.maximum(.1*(actual-lo), -.9*(actual-lo)) +
                              np.maximum(.9*(actual-hi), -.1*(actual-hi))) / 2
        yield {"model": name, "group": group, "n": len(rows), "mae": np.mean(error),
               "rmse": np.sqrt(np.mean(error**2)), "median_ae": np.median(error),
               "mae_when_abs_spread_ge_50": np.mean(error[spike]) if spike.any() else "",
               "coverage_80": coverage, "mean_pinball_10_90": pinball, "spike_precision_at_p20": precision,
               "spike_recall_at_p20": recall, "spike_brier": brier}



def dummies(codes):
    _, idx = np.unique(codes, return_inverse=True)
    return np.eye(idx.max()+1)[idx, 1:]


def fit_association(rows, cap):
    local = [datetime.fromisoformat(row["hour_start_local"]) for row in rows]
    columns = lambda name: np.asarray([row[name] for row in rows])
    surprise, high = columns("surprise_mw")/100, columns("high_expected_load")
    hi_temp, lo_temp = columns("forecast_high_f"), columns("forecast_low_f")
    y = columns("spread_usd_mwh")
    if cap:
        y = np.clip(y, -cap, cap)
    x = np.column_stack((
        np.ones(len(y)), surprise, surprise*high, high,
        columns("day_ahead_usd_mwh")/100, columns("forecast_mw")/1000,
        (hi_temp-60)/10, (lo_temp-45)/10,
        np.maximum(hi_temp-75, 0)/10, np.maximum(35-lo_temp, 0)/10,
        dummies([row["zone"] for row in rows]),
        dummies([d.weekday()*24+d.hour for d in local]),
        dummies([d.month for d in local]),
    ))
    xx = x.T @ x
    inverse = np.linalg.inv(xx)
    beta = np.linalg.solve(xx, x.T @ y)
    residual = y - x @ beta
    groups = defaultdict(list)
    for index, d in enumerate(local):
        groups[d.date() - timedelta(days=d.weekday())].append(index)
    scores = np.asarray([x[idx].T @ residual[idx] for idx in groups.values()])
    g, n, p = len(groups), len(y), x.shape[1]
    vcov = (g/(g-1))*((n-1)/(n-p)) * inverse @ (scores.T @ scores) @ inverse
    for name, terms in (("usual_expected_load", (1,0)), ("high_expected_load", (1,1)),
                        ("high_minus_usual", (0,1))):
        c = np.zeros(p)
        c[1:3] = terms
        effect = c @ beta
        radius = t.ppf(.975, g-1) * np.sqrt(c @ vcov @ c)
        yield {"specification": "raw" if cap is None else f"clipped_at_{cap}",
               "contrast": name, "rows": n, "week_clusters": g,
               "high_load_rows": high.sum(), "slope": effect,
               "lower_95": effect-radius, "upper_95": effect+radius}


def association(panel):
    samples = []
    for month in range(4, 13):
        start = stamp(f"2025-{month:02d}-01T00:00:00+00:00")
        stop = stamp(f"2025-{month+1:02d}-01T00:00:00+00:00") if month < 12 else stamp("2026-01-01T05:00:00+00:00")
        groups = defaultdict(list)
        for row in panel:
            end = row["interval_start_utc"]
            if start-120*DAY <= end < start and row["forecast_archive_utc"] <= start:
                groups[row["zone"]].append(row["forecast_mw"])
        cuts = {zone: np.quantile(values, .90) for zone, values in groups.items()}
        for row in panel:
            end = row["interval_start_utc"]
            if not start <= end < stop:
                continue
            expected, actual = row["forecast_mw"], row["actual_mw"]
            samples.append({"zone": row["zone"], "hour_start_local": utc(end).astimezone(EASTERN).isoformat(),
                            "surprise_mw": actual-expected, "day_ahead_usd_mwh": row["da"],
                            "forecast_mw": expected, "forecast_high_f": row["high_f"],
                            "forecast_low_f": row["low_f"], "spread_usd_mwh": row["rt"]-row["da"],
                            "high_expected_load": int(expected >= cuts[row["zone"]])})
    for units in ("100 MW", "one percentage point of expected load"):
        rows = samples if units == "100 MW" else [
            {**r, "surprise_mw": 10000*r["surprise_mw"]/r["forecast_mw"]} for r in samples
        ]
        for cap in (None, 250):
            for result in fit_association(rows, cap):
                yield {"surprise_unit": units, **result}


def run(db_path, output):
    with sqlite3.connect(db_path) as db:
        panel = markets(db)
    predictions = list(forecasts(panel))
    write_rows(output / "market_scorecard.csv", metrics(predictions))
    grouped = defaultdict(dict)
    for row in predictions:
        grouped[row["zone"], row["time"]][row["model"]] = abs(row["actual"] - row["prediction"])
    effects = []
    pairs = (("lgb_market_only", "zero"), ("lgb_market_only", "seasonal_median"),
             ("lgb_lagged_surprise", "lgb_market_only"), ("lgb_lagged_surprise", "zero"),
             ("lgb_lagged_surprise", "seasonal_median"))
    times = [key[1] for key in grouped]
    for model, ref in pairs:
        diff = [group[model] - group[ref] for group in grouped.values()]
        for block in (3, 7, 14):
            estimate, lo, hi, blocks = bootstrap_delta(times, diff, block)
            effects.append({"challenger": model, "reference": ref, "n": len(diff), "block_days": block,
                            "blocks": blocks, "delta_mae": estimate, "lower_95": lo, "upper_95": hi})
    write_rows(output / "market_contrasts.csv", effects)
    write_rows(output / "market_associations.csv", association(panel))
    distributions = []
    for zone in ("all", *ZONE_IDS):
        subset = [row for row in panel if zone in ("all", row["zone"])]
        spread = np.array([r["rt"] - r["da"] for r in subset])
        q = np.quantile(spread, [.01, .05, .5, .95, .99])
        distributions.append({"zone": zone, "n": len(subset), "negative_rt_share": np.mean([r["rt"] < 0 for r in subset]),
                              "negative_spread_share": np.mean(spread < 0), "abs_spread_ge_50_share": np.mean(abs(spread) >= 50),
                              "p01": q[0], "p05": q[1], "median": q[2], "p95": q[3], "p99": q[4],
                              "min": spread.min(), "max": spread.max()})
    write_rows(output / "spread_distribution.csv", distributions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=ROOT / "data/processed/research.sqlite")
    args = parser.parse_args()
    run(args.database, ROOT / "results")


if __name__ == "__main__":
    main()
