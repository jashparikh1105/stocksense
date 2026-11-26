"""Demand forecasting with automatic per-SKU model selection.

Model zoo
---------
* ``seasonal_naive``  - last season repeated (strong baseline)
* ``moving_average``  - mean of recent periods
* ``croston_sba``     - Croston / Syntetos-Boylan for intermittent demand
* ``ets``             - Holt-Winters exponential smoothing (damped trend,
                        additive seasonality when enough history)
* ``arima``           - ARIMA with Fourier terms for yearly seasonality
                        (dynamic harmonic regression), order picked by AIC
* ``xgboost``         - one *global* gradient-boosted model trained across
                        all SKUs on scaled lag / calendar features, forecast
                        recursively
* ``ensemble``        - equal-weight average of Croston, ARIMA and XGBoost
                        (forecast combination, the robust winner of the M4
                        competition family of results)

Selection
---------
Every model is back-tested with rolling-origin folds. The portfolio-wide
best model is the default; a SKU only gets its own specialist model when
that model beats the default by a clear margin (``switch_margin``) on the
pooled hold-out error. This *shrunk* selection avoids chasing noise in short
hold-out windows. The hold-out RMSE of
the chosen model is the forecast-error sigma used for safety stock, which is
more honest than using the raw demand standard deviation.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data import SEASON_LENGTH

MODEL_LABELS = {
    "seasonal_naive": "Seasonal naive",
    "moving_average": "Moving average",
    "croston_sba": "Croston (SBA)",
    "ets": "Holt-Winters (ETS)",
    "arima": "ARIMA + Fourier",
    "xgboost": "XGBoost (global)",
    "ensemble": "Ensemble (Croston+ARIMA+XGB)",
}
ENSEMBLE_MEMBERS = ["croston_sba", "arima", "xgboost"]
ALL_MODELS = list(MODEL_LABELS)


@dataclass
class ForecastConfig:
    freq: str = "W"
    horizon: int = 12
    test_periods: int = 12
    models: list[str] = field(default_factory=lambda: list(ALL_MODELS))
    min_history: int = 26  # periods of history below which only simple models run
    n_folds: int = 2       # rolling-origin folds (>=2 gives an honest auto-select score)
    switch_margin: float = 0.10  # SKU-specific model must beat portfolio best by this share

    @property
    def season(self) -> int:
        return SEASON_LENGTH[self.freq]


@dataclass
class ForecastResult:
    config: ForecastConfig
    history: pd.DataFrame          # period x sku actuals
    forecast: pd.DataFrame         # future period x sku (chosen model)
    lower: pd.DataFrame            # 80% interval
    upper: pd.DataFrame
    backtest: dict[str, pd.DataFrame]  # model -> test-period x sku predictions
    metrics: pd.DataFrame          # sku x model rows: wape, mase, bias, rmse
    best: pd.DataFrame             # per sku: model, wape, mase, bias, rmse, flags
    all_forecasts: dict[str, pd.DataFrame]
    honest_auto: pd.DataFrame | None = None
    early_choice: pd.Series | None = None
    test_actual: pd.DataFrame | None = None

    def _auto_test_pred(self) -> pd.DataFrame:
        test = self.history.iloc[-self.config.test_periods:]
        if self.honest_auto is not None:
            return self.honest_auto[test.columns]
        return pd.DataFrame({s: self.backtest[self.best.loc[s, "model"]][s] for s in test.columns})

    def window_accuracy(self, pred: pd.DataFrame | None = None) -> float:
        """1 - WAPE of each item's *total* demand over the hold-out window.

        This is the accuracy that matters for replenishment: an order covers
        weeks of demand, so week-to-week timing errors partly cancel out.
        """
        test = self.history.iloc[-self.config.test_periods:]
        pred = self._auto_test_pred() if pred is None else pred
        err = np.abs(pred[test.columns].sum() - test.sum()).sum()
        return float(1 - err / max(test.values.sum(), 1e-9))

    def leaderboard(self) -> pd.DataFrame:
        """Portfolio-level accuracy per model, plus the auto-selected mix."""
        test = self.history.iloc[-self.config.test_periods:]
        actual_sum = test.values.sum()
        rows = []
        for m, pred in self.backtest.items():
            cols = [c for c in test.columns if c in pred.columns]
            err = (pred[cols].values - test[cols].values)
            rows.append(dict(
                model=MODEL_LABELS[m],
                key=m,
                wape=np.abs(err).sum() / max(actual_sum, 1e-9),
                window_wape=1 - self.window_accuracy(pred),
                bias=err.sum() / max(actual_sum, 1e-9),
                skus_won=int((self.best["model"] == m).sum()),
            ))
        if self.honest_auto is not None:
            err = self.honest_auto[test.columns].values - test.values
            label = "Auto-select (chosen on earlier fold)"
        else:
            auto = pd.DataFrame({s: self.backtest[self.best.loc[s, "model"]][s] for s in test.columns})
            err = auto.values - test.values
            label = "Auto-select (in-sample choice)"
        rows.append(dict(model=label, key="auto",
                         wape=np.abs(err).sum() / max(actual_sum, 1e-9),
                         window_wape=1 - self.window_accuracy(),
                         bias=err.sum() / max(actual_sum, 1e-9), skus_won=len(self.best)))
        return pd.DataFrame(rows).sort_values("wape").reset_index(drop=True)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def wape(y: np.ndarray, f: np.ndarray) -> float:
    s = np.abs(y).sum()
    e = np.abs(f - y).sum()
    if s == 0:
        return 0.0 if e == 0 else np.inf
    return float(e / s)


def mase(y: np.ndarray, f: np.ndarray, train: np.ndarray) -> float:
    if len(train) < 2:
        return np.nan
    scale = np.mean(np.abs(np.diff(train)))
    if scale == 0:
        return np.nan
    return float(np.mean(np.abs(f - y)) / scale)


def bias(y: np.ndarray, f: np.ndarray) -> float:
    s = np.abs(y).sum()
    return float((f - y).sum() / s) if s else 0.0


def rmse(y: np.ndarray, f: np.ndarray) -> float:
    return float(np.sqrt(np.mean((f - y) ** 2)))


# --------------------------------------------------------------------------
# Local (per-SKU) models: f(y, h, season, dates_future) -> array(h)
# --------------------------------------------------------------------------

def _seasonal_naive(y, h, season, **_):
    if len(y) >= season:
        reps = int(np.ceil(h / season))
        return np.tile(y[-season:], reps)[:h]
    return np.repeat(y[-1] if len(y) else 0.0, h)


def _moving_average(y, h, season, **_):
    k = min(len(y), 8 if season >= 52 else 3)
    return np.repeat(y[-k:].mean() if k else 0.0, h)


def _croston_sba(y, h, season, alpha: float = 0.1, **_):
    nz = np.nonzero(y > 0)[0]
    if len(nz) == 0:
        return np.zeros(h)
    z = y[nz[0]]
    p = float(nz[0] + 1)
    last = nz[0]
    for i in nz[1:]:
        z = alpha * y[i] + (1 - alpha) * z
        p = alpha * (i - last) + (1 - alpha) * p
        last = i
    return np.repeat((1 - alpha / 2) * z / p, h)


def _ets(y, h, season, **_):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    if len(y) < 8 or y.sum() == 0:
        return _moving_average(y, h, season)
    seasonal = "add" if len(y) >= 2 * season + 4 else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = ExponentialSmoothing(
                y, trend="add", damped_trend=True, seasonal=seasonal,
                seasonal_periods=season if seasonal else None,
                initialization_method="estimated",
            ).fit(optimized=True, use_brute=False)
            f = m.forecast(h)
        except Exception:
            m = ExponentialSmoothing(y, trend=None, seasonal=None,
                                     initialization_method="estimated").fit()
            f = m.forecast(h)
    f = np.asarray(f, dtype=float)
    if not np.all(np.isfinite(f)):
        return _moving_average(y, h, season)
    return f


def _fourier(t: np.ndarray, season: int, k: int) -> np.ndarray:
    cols = []
    for j in range(1, k + 1):
        cols.append(np.sin(2 * np.pi * j * t / season))
        cols.append(np.cos(2 * np.pi * j * t / season))
    return np.column_stack(cols)


def _arima(y, h, season, **_):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    if len(y) < 16 or y.sum() == 0:
        return _moving_average(y, h, season)
    n = len(y)
    use_fourier = n >= 2 * season
    k = 2 if season >= 52 else 2
    t = np.arange(n + h)
    X = _fourier(t, season, k) if use_fourier else None
    Xtr, Xte = (X[:n], X[n:]) if X is not None else (None, None)
    best, best_aic = None, np.inf
    orders = [((1, 1, 1), "n"), ((0, 1, 1), "n"), ((1, 0, 0), "c"), ((1, 0, 1), "c")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order, trend in orders:
            try:
                res = SARIMAX(y, exog=Xtr, order=order, trend=trend, concentrate_scale=True,
                              enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=50)
                if np.isfinite(res.aic) and res.aic < best_aic:
                    best, best_aic = res, res.aic
            except Exception:
                continue
    if best is None:
        return _moving_average(y, h, season)
    f = np.asarray(best.forecast(h, exog=Xte), dtype=float)
    if not np.all(np.isfinite(f)) or np.abs(f).max() > 50 * (np.abs(y).max() + 1):
        return _moving_average(y, h, season)
    return f


LOCAL_MODELS = {
    "seasonal_naive": _seasonal_naive,
    "moving_average": _moving_average,
    "croston_sba": _croston_sba,
    "ets": _ets,
    "arima": _arima,
}


# --------------------------------------------------------------------------
# Global XGBoost model
# --------------------------------------------------------------------------

def _xgb_lags(season: int, n: int) -> list[int]:
    base = [1, 2, 3, 4, 6, 8, 13, 26, 52] if season >= 52 else [1, 2, 3, 6, 12]
    return [l for l in base if l < n - 4]


def _xgb_features(mat: np.ndarray, t_idx: int, lags: list[int], season: int, pos: np.ndarray) -> np.ndarray:
    """Features for all SKUs at time index t_idx (predicting mat[:, t_idx]).

    mat: sku x time (scaled). pos: period-of-year position for t_idx.
    """
    feats = [mat[:, t_idx - l] for l in lags]
    for w in (4, 13) if season >= 52 else (3, 6):
        w = min(w, t_idx)
        feats.append(mat[:, t_idx - w:t_idx].mean(axis=1))
    feats.append(np.repeat(np.sin(2 * np.pi * pos / season), mat.shape[0]))
    feats.append(np.repeat(np.cos(2 * np.pi * pos / season), mat.shape[0]))
    nz = (mat[:, max(0, t_idx - 13):t_idx] > 0).mean(axis=1)  # recent sale frequency
    feats.append(nz)
    return np.column_stack(feats)


def _period_pos(dates: pd.DatetimeIndex, freq: str) -> np.ndarray:
    if freq == "W":
        return ((dates.dayofyear.values - 1) / 7.0)
    return dates.month.values - 1.0


def xgboost_global(train: pd.DataFrame, h: int, freq: str, future_index: pd.DatetimeIndex,
                   seed: int = 0) -> pd.DataFrame:
    import xgboost as xgb

    season = SEASON_LENGTH[freq]
    vals = train.values.T.astype(float)  # sku x time
    n_sku, n = vals.shape
    scale = vals.mean(axis=1, keepdims=True)
    scale[scale == 0] = 1.0
    mat = vals / scale
    lags = _xgb_lags(season, n)
    if not lags or n < 20:
        return pd.DataFrame(np.repeat(vals[:, -8:].mean(axis=1, keepdims=True), h, axis=1).T,
                            index=future_index, columns=train.columns)
    start = max(lags + [13])
    pos_all = _period_pos(train.index, freq)
    X, Y = [], []
    for t in range(start, n):
        X.append(_xgb_features(mat, t, lags, season, pos_all[t]))
        Y.append(mat[:, t])
    X = np.vstack(X)
    Y = np.concatenate(Y)
    model = xgb.XGBRegressor(
        n_estimators=350, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.9, min_child_weight=3, objective="reg:tweedie",
        tweedie_variance_power=1.3, random_state=seed, n_jobs=2, verbosity=0,
    )
    model.fit(X, Y)
    ext = np.concatenate([mat, np.zeros((n_sku, h))], axis=1)
    pos_f = _period_pos(future_index, freq)
    for j in range(h):
        t = n + j
        ext[:, t] = np.maximum(model.predict(_xgb_features(ext, t, lags, season, pos_f[j])), 0)
    out = ext[:, n:] * scale
    return pd.DataFrame(out.T, index=future_index, columns=train.columns)


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def _future_index(last: pd.Timestamp, h: int, freq: str) -> pd.DatetimeIndex:
    step = pd.offsets.Week(weekday=0) if freq == "W" else pd.offsets.MonthBegin()
    return pd.date_range(last + step, periods=h, freq=step)


def _trim_leading_zeros(y: np.ndarray) -> np.ndarray:
    nz = np.nonzero(y)[0]
    return y[nz[0]:] if len(nz) else y


def _local_one(fn, y: np.ndarray, h: int, season: int, simple_only: bool) -> np.ndarray:
    y = _trim_leading_zeros(y)
    f = _moving_average(y, h, season) if simple_only else fn(y, h, season)
    return np.clip(np.asarray(f, dtype=float), 0, None)


def _store(cache: dict, out: dict, models: list[str]) -> dict:
    cache.update(out)
    return {m: out[m] for m in models}


def _forecast_all(train: pd.DataFrame, h: int, cfg: ForecastConfig, models: list[str],
                  n_jobs: int = -1, cache: dict | None = None) -> dict[str, pd.DataFrame]:
    fidx = _future_index(train.index[-1], h, cfg.freq)
    out: dict[str, pd.DataFrame] = {}
    base = [m for m in models if m != "ensemble"]
    if "ensemble" in models:
        base += [m for m in ENSEMBLE_MEMBERS if m not in base]
    if cache:
        out.update({m: cache[m] for m in base if m in cache})
    for m in base:
        if m in out:
            continue
        if m == "xgboost":
            out[m] = xgboost_global(train, h, cfg.freq, fidx).clip(lower=0)
            continue
        fn = LOCAL_MODELS[m]
        args = []
        for sku in train.columns:
            y = train[sku].values.astype(float)
            simple_only = m in ("ets", "arima") and len(_trim_leading_zeros(y)) < cfg.min_history
            args.append((y, simple_only))
        if m in ("ets", "arima") and len(args) > 4 and n_jobs != 1:
            from joblib import Parallel, delayed
            res = Parallel(n_jobs=n_jobs, prefer="processes")(
                delayed(_local_one)(fn, y, h, cfg.season, so) for y, so in args)
        else:
            res = [_local_one(fn, y, h, cfg.season, so) for y, so in args]
        out[m] = pd.DataFrame(dict(zip(train.columns, res)), index=fidx)
    if "ensemble" in models:
        out["ensemble"] = sum(out[m] for m in ENSEMBLE_MEMBERS) / len(ENSEMBLE_MEMBERS)
    return {m: out[m] for m in models} if cache is None else _store(cache, out, models)


def run_forecast(history: pd.DataFrame, cfg: ForecastConfig | None = None,
                 progress=None, n_jobs: int = -1) -> ForecastResult:
    """Back-test every model with rolling-origin folds, pick the best per SKU,
    and forecast ahead.

    With ``n_folds >= 2`` the reported accuracy of the auto-selector is
    *honest*: models are chosen on the earlier fold(s) and scored on the most
    recent fold, which the selector never saw. The final model choice then
    uses all folds.

    progress: optional callable(fraction, message) for UI progress bars.
    """
    cfg = cfg or ForecastConfig()
    models = [m for m in cfg.models if m in MODEL_LABELS]
    if "ensemble" in models and not all(m in models for m in ENSEMBLE_MEMBERS):
        models.remove("ensemble")  # only combine models the user asked for
    if not models:
        raise ValueError("Select at least one model")
    n = len(history)
    T = int(min(cfg.test_periods, max(2, n // 4)))
    cfg.test_periods = T
    n_folds = int(cfg.n_folds)
    while n_folds > 1 and n - n_folds * T < max(16, cfg.min_history):
        n_folds -= 1
    cfg.n_folds = n_folds

    def tick(frac, msg):
        if progress:
            progress(frac, msg)

    # 1) rolling-origin back-test
    fold_preds: list[dict[str, pd.DataFrame]] = []
    rows = []
    total = n_folds * len(models)
    step = 0
    for k in range(n_folds):
        cut = n - (n_folds - k) * T
        train, test = history.iloc[:cut], history.iloc[cut:cut + T]
        preds = {}
        cache: dict = {}
        for m in models:
            tick(0.03 + 0.62 * step / total, f"Back-test fold {k + 1}/{n_folds}: {MODEL_LABELS[m]}")
            step += 1
            preds[m] = _forecast_all(train, T, cfg, [m], n_jobs, cache)[m].copy()
            preds[m].index = test.index
            for sku in history.columns:
                y, f, tr = test[sku].values, preds[m][sku].values, train[sku].values
                rows.append(dict(fold=k, sku=sku, model=m, wape=wape(y, f), mase=mase(y, f, tr),
                                 bias=bias(y, f), sse=float(((f - y) ** 2).sum()), n=len(y),
                                 abs_err=float(np.abs(f - y).sum()), actual=float(np.abs(y).sum())))
        fold_preds.append(preds)
    allm = pd.DataFrame(rows)

    def choose(df: pd.DataFrame) -> pd.Series:
        """Pick best model per SKU from pooled errors in df."""
        g = df.groupby(["sku", "model"]).agg(abs_err=("abs_err", "sum"), actual=("actual", "sum"),
                                             sse=("sse", "sum"), n=("n", "sum")).reset_index()
        g["wape"] = np.where(g["actual"] > 0, g["abs_err"] / g["actual"].clip(lower=1e-9),
                             np.where(g["abs_err"] > 0, 1e9, 0))
        g["rmse"] = np.sqrt(g["sse"] / g["n"])
        tot = g.groupby("model")[["abs_err", "actual"]].sum()
        portfolio_best = (tot["abs_err"] / tot["actual"].clip(lower=1e-9)).idxmin()
        out = {}
        simple = {"moving_average", "croston_sba", "seasonal_naive"}
        for sku, gg in g.groupby("sku", sort=False):
            default = portfolio_best
            if short_hist[sku] and gg["model"].isin(simple).any():
                gg = gg[gg["model"].isin(simple)]
                default = gg.sort_values(["wape", "rmse"]).iloc[0]["model"]
            cand = gg.assign(w=gg["wape"].round(4)).sort_values(["w", "rmse"]).iloc[0]
            d = gg[gg["model"] == default]
            if len(d) and cand["model"] != default:
                dw = float(d["wape"].iloc[0])
                out[sku] = cand["model"] if cand["wape"] < (1 - cfg.switch_margin) * dw else default
            else:
                out[sku] = cand["model"] if not len(d) else default
        return pd.Series(out)

    short_hist = {s: len(_trim_leading_zeros(history[s].values)) < cfg.min_history for s in history.columns}

    # 2) honest estimate of the auto-selector (choose on earlier folds)
    last = fold_preds[-1]
    test_last = history.iloc[n - T:]
    if n_folds >= 2:
        early_choice = choose(allm[allm["fold"] < n_folds - 1])
        honest = pd.DataFrame({s: last[early_choice[s]][s] for s in history.columns})
    else:
        early_choice = None
        honest = None

    # 3) final choice uses all folds; sigma = pooled hold-out RMSE of that model
    final_choice = choose(allm)
    pooled = allm.groupby(["sku", "model"]).agg(sse=("sse", "sum"), n=("n", "sum")).reset_index()
    pooled["rmse"] = np.sqrt(pooled["sse"] / pooled["n"])
    pooled = pooled.set_index(["sku", "model"])["rmse"]
    lastm = allm[allm["fold"] == n_folds - 1].set_index(["sku", "model"])
    metrics = lastm[["wape", "mase", "bias"]].join(pooled.rename("rmse")).reset_index()

    best_rows = []
    for sku in history.columns:
        m = final_choice[sku]
        lm = lastm.loc[(sku, m)]
        zero_share = float((history[sku] == 0).mean())
        best_rows.append(dict(
            sku=sku, model=m, wape=lm["wape"], mase=lm["mase"], bias=lm["bias"], rmse=pooled[(sku, m)],
            short_history=short_hist[sku], intermittent=zero_share > 0.3, zero_share=zero_share,
            nonzero_periods=int((history[sku] > 0).sum()),
        ))
    best = pd.DataFrame(best_rows).set_index("sku")

    # 4) refit chosen models on full history and forecast the horizon
    needed = sorted(set(best["model"]))
    tick(0.7, "Fitting final models on full history...")
    all_fc = _forecast_all(history, cfg.horizon, cfg, needed, n_jobs, {})
    fidx = all_fc[needed[0]].index
    forecast = pd.DataFrame({s: all_fc[best.loc[s, "model"]][s].values for s in history.columns}, index=fidx)

    # 5) 80% intervals: normal approx with hold-out RMSE (floored at Poisson noise)
    z80 = 1.2816
    sig = np.maximum(best["rmse"].values, np.sqrt(np.maximum(forecast.mean().values, 0)))
    lower = (forecast - z80 * sig).clip(lower=0)
    upper = forecast + z80 * sig
    tick(1.0, "Done")
    res = ForecastResult(cfg, history, forecast, lower, upper, last, metrics, best, all_fc)
    res.honest_auto = honest
    res.early_choice = early_choice
    res.test_actual = test_last
    return res
