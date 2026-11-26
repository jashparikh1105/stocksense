import numpy as np
import pandas as pd
import pytest

from stocksense.data import build_series
from stocksense.forecasting import (ForecastConfig, _croston_sba, _seasonal_naive, bias, mase, run_forecast,
                                    wape)
from stocksense.synth import generate_dataset


def test_metrics():
    y = np.array([10.0, 0.0, 10.0])
    f = np.array([8.0, 2.0, 10.0])
    assert wape(y, f) == pytest.approx(4 / 20)
    assert bias(y, f) == pytest.approx(0.0)
    assert wape(np.zeros(3), np.zeros(3)) == 0.0
    assert mase(y, f, np.array([0.0, 10.0, 0.0])) == pytest.approx((4 / 3) / 10)


def test_seasonal_naive_repeats_last_season():
    y = np.arange(10, dtype=float)
    assert _seasonal_naive(y, 6, 4).tolist() == [6, 7, 8, 9, 6, 7]


def test_croston_on_regular_intermittent_series():
    # demand of 10 every 5th period -> true rate 2/period; SBA is slightly debiased below
    y = np.tile([10.0, 0, 0, 0, 0], 40)
    f = _croston_sba(y, 3, 52)
    assert np.allclose(f, f[0])
    assert 1.8 < f[0] < 2.05


@pytest.fixture(scope="module")
def small_history():
    sales, _ = generate_dataset("retail", years=2.5, seed=3)
    keep = sales["sku"].isin(sales["sku"].unique()[:6])
    return build_series(sales[keep], "W")


def test_run_forecast_shapes_and_validity(small_history):
    cfg = ForecastConfig(horizon=8, test_periods=8, models=["seasonal_naive", "moving_average", "croston_sba", "xgboost"])
    res = run_forecast(small_history, cfg, n_jobs=1)
    assert res.forecast.shape == (8, small_history.shape[1])
    assert (res.forecast >= 0).all().all()
    assert (res.upper >= res.forecast).all().all() and (res.lower <= res.forecast).all().all()
    assert set(res.best["model"]) <= set(cfg.models)
    assert res.honest_auto is not None  # two folds -> out-of-sample auto-select score
    lb = res.leaderboard()
    assert "auto" in lb["key"].values and lb["wape"].notna().all()
    assert 0 < res.window_accuracy() <= 1
    # forecast index continues right after history
    assert res.forecast.index[0] == small_history.index[-1] + pd.Timedelta(days=7)


def test_forecast_beats_naive_on_seasonal_retail(small_history):
    cfg = ForecastConfig(horizon=8, test_periods=8, models=["seasonal_naive", "croston_sba", "arima", "xgboost", "ensemble"])
    res = run_forecast(small_history, cfg, n_jobs=1)
    lb = res.leaderboard().set_index("key")
    assert lb.loc["auto", "wape"] < lb.loc["seasonal_naive", "wape"]


def test_ensemble_dropped_if_members_missing(small_history):
    cfg = ForecastConfig(horizon=4, test_periods=6, models=["moving_average", "ensemble"])
    res = run_forecast(small_history, cfg, n_jobs=1)
    assert set(res.backtest) == {"moving_average"}
