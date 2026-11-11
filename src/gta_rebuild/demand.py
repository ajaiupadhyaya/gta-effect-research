"""Rolling load benchmarks with explicit issue times and train-only calibration."""

import argparse
import gzip
import io
import csv
import sqlite3
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np

from .common import DAY, HOUR, ROOT, SEED, WEEK, bootstrap_delta, stamp, utc, write_rows
from .warehouse import ZONES, eligible

TEST_START = stamp("2025-01-01T00:00:00+00:00")
TEST_STOP = stamp("2026-01-01T00:00:00+00:00")
HORIZONS = ("1h_before_start", "4h_before_start", "D-1_local_noon")
LAGS = (4, 5, 7, 8, 12, 24, 48, 168, 336, 504, 672)
MODEL_NAMES = ("daily_available", "prior_week", "four_week_median", "ridge", "additive", "lightgbm")


def origin(target_end, zone, horizon):
    start = target_end - HOUR
    if horizon == "D-1_local_noon":
        local = utc(start).astimezone(zone)
        return stamp(datetime.combine(local.date() - timedelta(days=1), time(12), zone))
    return start - (HOUR if horizon == "1h_before_start" else 4 * HOUR)


def load_lag(load, end, issued, latency=2 * HOUR):
    if end + latency > issued:
        return np.nan
    return load.get(end, np.nan)


def dataset(load, zone, horizon, weather=None):
    timestamps, origins, actuals, feature, seasonal, temperatures = [], [], [], [], [], []
    for end in sorted(load):
        issued = origin(end, zone, horizon)
        values = [load_lag(load, end - k * HOUR, issued) for k in LAGS]
        daily = values[5] if np.isfinite(values[5]) else values[6]
        weekly = values[-4:]
        if not np.isfinite([daily, *weekly]).all():
            continue
        local = utc(end - HOUR).astimezone(zone)
        day_angle = 2 * np.pi * local.timetuple().tm_yday / 365.25
        clock = local.hour
        calendar = [np.sin(2*np.pi*clock/24), np.cos(2*np.pi*clock/24),
                    np.sin(2*np.pi*clock/12), np.cos(2*np.pi*clock/12),
                    np.sin(day_angle), np.cos(day_angle),
                    *(local.weekday() == d for d in range(6)), int(local.weekday() >= 5),
                    clock, local.weekday()]
        temperatures.append(weather_at(weather or {}, local.date(), issued))
        timestamps.append(end)
        origins.append(issued)
        actuals.append(load[end])
        feature.append([*values, *calendar])
        seasonal.append([daily, weekly[0], np.median(weekly)])
    return tuple(np.asarray(v) for v in (timestamps, origins, actuals, feature, seasonal, temperatures))


def weather_at(weather, day, issued):
    reading = weather.get(day.isoformat())
    if reading is not None and eligible(reading[2], issued):
        return reading[:2]
    return (np.nan, np.nan)


def design(x, method, weather=None):
    if method == "additive":
        lags = x[:, :len(LAGS)]
        reference = x[:, LAGS.index(168):LAGS.index(168)+1]
        ratios = np.divide(lags, reference) - 1
        basis = [np.maximum(ratios[:, [0, 5, 6]] - knot, 0) for knot in (-.12, 0, .12)]
        x = np.column_stack((x, *basis))
    if weather is not None:
        lo, hi = weather.T
        x = np.column_stack((x, lo, hi, np.maximum(35-lo, 0), np.maximum(hi-75, 0)))
    return x


def regularized(train, y, test, penalty):
    usable = np.isfinite(train).any(axis=0)
    train, test = train[:, usable], test[:, usable]
    fill = np.nanmedian(train, axis=0)
    train, test = (np.where(np.isnan(value), fill, value) for value in (train, test))
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale == 0] = 1
    train, test = (value - mean for value in (train, test))
    train, test = (value / scale for value in (train, test))
    center = np.mean(y)
    gram = train.T @ train + penalty * np.eye(train.shape[1])
    return center + test @ np.linalg.solve(gram, train.T @ (y - center))


def bounded_weather_ridge(train, y, test, penalty):
    # Fixed training support cap for the four appended weather features.
    adjusted = test.copy()
    lower, upper = np.nanmin(train[:, -4:], axis=0), np.nanmax(train[:, -4:], axis=0)
    adjusted[:, -4:] = np.clip(adjusted[:, -4:], lower, upper)
    return regularized(train, y, adjusted, penalty)


def boosted(train, y, test, rounds, objective="regression_l1", alpha=None):
    params = dict(objective=objective, num_threads=2, learning_rate=.075, num_leaves=15,
                  min_data_in_leaf=50, verbosity=-1, force_col_wise=True,
                  deterministic=True, seed=SEED)
    if alpha is not None:
        params["alpha"] = alpha
    model = lgb.train(params, lgb.Dataset(train, label=y), num_boost_round=rounds)
    return model.predict(test, num_threads=2)


def select(t, issued, y, x, predictor, candidates):
    losses = np.zeros(len(candidates))
    for begin in (stamp("2024-11-01T00:00:00+00:00"), stamp("2024-12-01T00:00:00+00:00")):
        valid = (t >= begin) & (t < begin + 20 * DAY)
        cutoff = int(issued[valid].min())
        fit = (t >= begin - 180 * DAY) & (t + 2 * HOUR <= cutoff)
        for index, candidate in enumerate(candidates):
            estimate = predictor(x[fit], y[fit], x[valid], candidate)
            losses[index] += np.mean(abs(y[valid] - estimate))
    return candidates[int(np.argmin(losses))]


def fit_dates():
    for month in range(1, 13):
        start = stamp(f"2025-{month:02d}-01T00:00:00+00:00")
        end = TEST_STOP if month == 12 else stamp(f"2025-{month+1:02d}-01T00:00:00+00:00")
        yield start, end


def estimate_one(load, ba, zone, horizon, weather):
    ts, issued, y, raw, seasonal, temp = dataset(load, zone, horizon, weather)
    weather_run = ba == "NYIS" and horizon == HORIZONS[0]
    designs = {"ridge": design(raw, "ridge"), "additive": design(raw, "additive"), "lightgbm": raw}
    if weather_run:
        designs.update({"ridge_weather": design(raw, "ridge", temp),
                        "additive_weather": design(raw, "additive", temp),
                        "bounded_weather": design(raw, "ridge", temp)})
    predictors = {"lightgbm": boosted, "bounded_weather": bounded_weather_ridge}
    chosen = {name: select(ts, issued, y, values, predictors.get(name, regularized),
                           (60, 120) if name == "lightgbm" else (10, 100, 1000))
              for name, values in designs.items()}
    audits = []
    for start, stop in fit_dates():
        test = (ts >= start) & (ts < stop)
        cutoff = int(issued[test].min())
        fit = (ts >= start - 180 * DAY) & (ts + 2 * HOUR <= cutoff)
        # A separate past tail calibrates a symmetric interval about the ridge point forecast.
        cal = fit & (ts >= cutoff - 28 * DAY)
        cal_cutoff = int(issued[cal].min())
        cal_fit = fit & (ts + 2 * HOUR <= cal_cutoff)
        ridge = designs["ridge"]
        residuals = abs(y[cal] - regularized(ridge[cal_fit], y[cal_fit], ridge[cal], chosen["ridge"]))
        quantile = min(1, np.ceil((len(residuals) + 1) * .8) / len(residuals))
        radius = float(np.quantile(residuals, quantile, method="higher"))
        results = {name: seasonal[test, idx] for idx, name in enumerate(MODEL_NAMES[:3])}
        for name, values in designs.items():
            fn = predictors.get(name, regularized)
            results[name] = fn(values[fit], y[fit], values[test], chosen[name])
        scale = float(np.mean(abs(y[fit] - seasonal[fit, 1])))
        audits.append({"ba": ba, "horizon": horizon, "target_start_utc": utc(start).isoformat(),
                       "fit_cutoff_utc": utc(cutoff).isoformat(),
                       "latest_training_label_end_utc": utc(ts[fit].max()).isoformat(),
                       "first_issue_utc": utc(issued[test].min()).isoformat(),
                       "test_rows": int(test.sum()), "hyperparameters": str(chosen)})
        load_edges = np.quantile(seasonal[fit, 2], np.arange(.1, 1, .1))
        past_temps = temp[fit, 1]
        past_temps = past_temps[np.isfinite(past_temps)]
        temp_edges = np.quantile(past_temps, [.25, .5, .75]) if len(past_temps) else []
        for i, index in enumerate(np.flatnonzero(test)):
            local = utc(ts[index] - HOUR).astimezone(zone)
            base = {"ba": ba, "horizon": horizon, "target_end": int(ts[index]), "origin": int(issued[index]),
                    "actual_mw": y[index], "scale_mw": scale, "local_month": local.month,
                    "local_hour": local.hour, "weekday": local.weekday(),
                    "high_expected_load": int(results["four_week_median"][i] >= load_edges[-1]),
                    "expected_load_decile": int(np.searchsorted(load_edges, results["four_week_median"][i])) + 1,
                    "temperature_quartile": int(np.searchsorted(temp_edges, temp[index, 1])) + 1
                    if np.isfinite(temp[index, 1]) and len(temp_edges) else 0,
                    "weather_available": int(np.isfinite(temp[index]).all())}
            for name, values in results.items():
                value = values[i]
                if name.endswith("_weather") and not base["weather_available"]:
                    continue
                yield ({**base, "model": name, "forecast_mw": value,
                        "lower_mw": value - radius if name == "ridge" else "",
                        "upper_mw": value + radius if name == "ridge" else ""}, None)
    for row in audits:
        yield None, row


def scores(rows):
    groups = {}
    for row in rows:
        month = row["local_month"]
        season = ("DJF", "MAM", "JJA", "SON")[(month % 12) // 3]
        scope = ("all", f"month_{month:02}", season, f"hour_{row['local_hour']:02}",
                 f"expected_decile_{row['expected_load_decile']}",
                 f"temperature_quartile_{row['temperature_quartile']}" if row["temperature_quartile"]
                 else "temperature_unavailable",
                 "weekend" if row["weekday"] >= 5 else "weekday",
                 "high_expected" if row["high_expected_load"] else "usual_expected")
        for segment in scope:
            key = row["ba"], row["horizon"], row["model"], segment
            groups.setdefault(key, []).append(row)
    for (ba, horizon, model, group), group_rows in sorted(groups.items()):
        actual = np.array([r["actual_mw"] for r in group_rows])
        pred = np.array([r["forecast_mw"] for r in group_rows])
        scale = np.array([r["scale_mw"] for r in group_rows])
        error = actual - pred
        absolute = abs(error)
        coverage = width = pinball = ""
        if model == "ridge":
            low, high = (np.array([r[field] for r in group_rows]) for field in ("lower_mw", "upper_mw"))
            coverage = float(np.mean((low <= actual) & (actual <= high)))
            width = float(np.mean(high-low))
            pinball = float(np.mean(np.maximum(.1 * (actual-low), -.9 * (actual-low)) +
                                    np.maximum(.9 * (actual-high), -.1 * (actual-high))) / 2)
        times = np.array([r["target_end"] for r in group_rows])
        adjacent = np.diff(times) == HOUR
        acf = ""
        if adjacent.sum() >= 10 and np.std(error[:-1][adjacent]) > 0 and np.std(error[1:][adjacent]) > 0:
            acf = float(np.corrcoef(error[:-1][adjacent], error[1:][adjacent])[0, 1])
        yield {"ba": ba, "horizon": horizon, "model": model, "group": group, "n": len(error),
               "mae_mw": np.mean(absolute), "rmse_mw": np.sqrt(np.mean(error**2)),
               "wape": absolute.sum() / abs(actual).sum(), "mase": np.mean(absolute / scale),
               "bias_mw": np.mean(error), "lag1_residual_acf": acf, "p95_ae_mw": np.quantile(absolute, .95),
               "coverage_80": coverage, "interval_width_mw": width, "avg_pinball_10_90_mw": pinball}


def contrasts(rows):
    paired = {}
    for row in rows:
        paired.setdefault((row["horizon"], row["ba"], row["target_end"]), {})[row["model"]] = row
    for horizon in HORIZONS:
        for model, ref in (("ridge", "daily_available"), ("additive", "ridge"), ("lightgbm", "ridge"),
                           ("ridge_weather", "ridge"), ("additive_weather", "additive"),
                           ("bounded_weather", "ridge")):
            matched = [(key[2], abs(group[model]["actual_mw"] - group[model]["forecast_mw"]),
                        abs(group[ref]["actual_mw"] - group[ref]["forecast_mw"]), group[ref]["scale_mw"])
                       for key, group in paired.items() if key[0] == horizon and model in group and ref in group]
            if not matched:
                continue
            t, loss, base, scale = np.asarray(matched).T
            for days in (3, 7, 14):
                effect, low, high, blocks = bootstrap_delta(t, (loss-base)/scale, days)
                yield {"horizon": horizon, "challenger": model, "reference": ref, "n": len(t),
                       "block_days": days, "blocks": blocks, "delta_mase": effect, "lower_95": low,
                       "upper_95": high, "challenger_mase": np.mean(loss/scale),
                       "reference_mase": np.mean(base/scale), "delta_mae_mw": np.mean(loss-base)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=ROOT / "data/processed/research.sqlite")
    args = parser.parse_args()
    with sqlite3.connect(args.database) as db:
        weather = {r[0]: r[1:] for r in db.execute("SELECT * FROM weather")}
        all_rows, audits = [], []
        for ba, zone in ZONES.items():
            load = dict(db.execute("SELECT interval_end_utc, mw FROM eia_load WHERE ba=?", (ba,)))
            for horizon in HORIZONS:
                for row, audit in estimate_one(load, ba, ZoneInfo(zone), horizon, weather if ba == "NYIS" else {}):
                    if row is not None:
                        all_rows.append(row)
                    else:
                        audits.append(audit)
                print(f"{ba}: {horizon}", flush=True)
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    with (output / "demand_predictions.csv.gz").open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, all_rows[0])
                writer.writeheader()
                writer.writerows(all_rows)
    write_rows(output / "model_scorecard.csv", scores(all_rows))
    write_rows(output / "demand_contrasts.csv", contrasts(all_rows))
    write_rows(output / "fold_audit.csv", audits)


if __name__ == "__main__":
    main()
