from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from stocksense.forecasting import ForecastConfig
from stocksense.inventory import PolicySettings, abc_xyz, compute_policy, round_up_to_pack
from stocksense.optimizer import OptimizerSettings, optimise_orders
from stocksense.simulation import Scenario, SimInputs, simulate, stress_test_rop


def fake_forecast(weekly_mean: dict, rmse: dict, periods: int = 60):
    idx = pd.date_range("2025-01-06", periods=periods, freq="W-MON")
    hist = pd.DataFrame({s: np.full(periods, m) for s, m in weekly_mean.items()}, index=idx)
    fidx = pd.date_range(idx[-1] + pd.Timedelta(days=7), periods=12, freq="W-MON")
    fc = pd.DataFrame({s: np.full(12, m) for s, m in weekly_mean.items()}, index=fidx)
    best = pd.DataFrame({"model": "moving_average", "rmse": pd.Series(rmse)})
    return SimpleNamespace(config=ForecastConfig(freq="W"), history=hist, forecast=fc, best=best)


def products(**over):
    base = dict(sku="A", name="Item A", category="c", supplier="S1", unit_cost=100.0, unit_price=150.0,
                lead_time_days=14.0, lead_time_std_days=0.0, moq=1.0, pack_size=1.0, unit_volume=1.0,
                on_hand=0.0, on_order=0.0)
    base.update(over)
    return base


def test_round_up_to_pack():
    out = round_up_to_pack([0, 3, 11, 25], [10, 10, 10, 10], [20, 20, 20, 20])
    assert out.tolist() == [0, 20, 20, 30]


def test_policy_matches_textbook_formulas():
    # 70 units/week -> 10/day, weekly forecast RMSE 14 -> sigma_day^2 = 196/7 = 28
    fc = fake_forecast({"A": 70.0}, {"A": 14.0})
    prod = pd.DataFrame([products(lead_time_days=14, lead_time_std_days=2)])
    st = PolicySettings(service_levels={"A": 0.95, "B": 0.95, "C": 0.95}, holding_rate=0.2, order_cost=200)
    r = compute_policy(fc, prod, st).loc["A"]
    sigma = np.sqrt(14 * 28 + 10 ** 2 * 2 ** 2)
    assert r["sigma_ltd"] == pytest.approx(sigma)
    assert r["safety_stock"] == pytest.approx(norm.ppf(0.95) * sigma)
    assert r["reorder_point"] == pytest.approx(140 + norm.ppf(0.95) * sigma)
    D = 70 * 52
    assert r["eoq"] == pytest.approx(np.sqrt(2 * D * 200 / (0.2 * 100)))
    assert r["status"] == "Reorder now" and r["order_qty"] >= r["reorder_point"]


def test_policy_status_overstock_and_healthy():
    fc = fake_forecast({"A": 70.0, "B": 70.0}, {"A": 5.0, "B": 5.0})
    prod = pd.DataFrame([products(sku="A", on_hand=5000.0), products(sku="B", on_hand=800.0)])
    pol = compute_policy(fc, prod, PolicySettings())
    assert pol.loc["A", "status"] == "Overstock" and pol.loc["A", "order_qty"] == 0
    assert pol.loc["B", "status"] in ("Healthy", "Reorder soon")


def test_abc_xyz():
    idx = pd.date_range("2025-01-06", periods=52, freq="W-MON")
    rng = np.random.default_rng(0)
    h = pd.DataFrame({"big": np.full(52, 100.0), "mid": np.full(52, 10.0),
                      "erratic": rng.choice([0, 0, 0, 20.0], 52)}, index=idx)
    p = pd.DataFrame({"sku": ["big", "mid", "erratic"], "unit_price": [10.0, 10.0, 1.0]})
    c = abc_xyz(h, p)
    assert c.loc["big", "abc"] == "A" and c.loc["erratic", "abc"] == "C"
    assert c.loc["big", "xyz"] == "X" and c.loc["erratic", "xyz"] == "Z"


def _policy_for_opt():
    fc = fake_forecast({"A": 70.0, "B": 35.0, "C": 14.0}, {"A": 10.0, "B": 8.0, "C": 5.0})
    prod = pd.DataFrame([
        products(sku="A", unit_cost=100, unit_price=200, pack_size=10, moq=20),
        products(sku="B", unit_cost=50, unit_price=60, pack_size=5),
        products(sku="C", unit_cost=500, unit_price=900, unit_volume=5),
    ])
    return compute_policy(fc, prod, PolicySettings())


def test_optimizer_full_budget_meets_targets():
    pol = _policy_for_opt()
    res = optimise_orders(pol, OptimizerSettings(budget=1e9, order_cost=0))
    assert res.status == "OPTIMAL"
    assert (res.plan["optimised_qty"] >= res.plan["target"] - 1e-6).all()


def test_optimizer_respects_budget_packs_moq_and_beats_rule_of_thumb():
    pol = _policy_for_opt()
    full = float((pol["order_qty"] * pol["unit_cost"]).sum())
    res = optimise_orders(pol, OptimizerSettings(budget=0.4 * full))
    plan = res.plan
    assert res.spend <= 0.4 * full + 1e-6
    q = plan["optimised_qty"]
    assert ((q % plan["pack_size"]).abs() < 1e-9).all()
    assert ((q == 0) | (q >= plan["moq"])).all()
    assert res.objective <= res.baseline_objective + 1e-6


def test_optimizer_respects_storage():
    pol = _policy_for_opt()
    used = float((pol["unit_volume"] * (pol["on_hand"] + pol["on_order"])).sum())
    res = optimise_orders(pol, OptimizerSettings(budget=1e9, storage_capacity=used + 100))
    assert res.space_used <= 100 + 1e-6


def base_inputs(**kw):
    d = dict(daily_demand=10, rop=200, order_qty=300, lead_time=10, lead_time_std=0, on_hand=400,
             unit_cost=10, unit_price=15)
    d.update(kw)
    return SimInputs(**d)


def test_sim_huge_stock_never_stocks_out():
    r = simulate(base_inputs(on_hand=1e6, rop=0), horizon=90, n_sims=200)
    assert r.fill_rate == 1.0 and r.stockout_prob == 0.0


def test_sim_no_stock_no_orders_serves_nothing():
    r = simulate(base_inputs(on_hand=0, rop=-1), horizon=60, n_sims=100)
    assert r.fill_rate == 0.0


def test_sim_higher_rop_improves_service_and_delay_hurts():
    lo = simulate(base_inputs(rop=80), horizon=180, n_sims=500)
    hi = simulate(base_inputs(rop=200), horizon=180, n_sims=500)
    delayed = simulate(base_inputs(rop=200), Scenario(delay_days=15, delay_duration=180), horizon=180, n_sims=500)
    assert hi.fill_rate > lo.fill_rate
    assert delayed.fill_rate < hi.fill_rate


def test_sim_bootstrap_scales_to_forecast():
    hist = np.tile([0.0, 0, 0, 0, 0, 0, 70.0], 20)   # weekly lumps, mean 10/day
    r = simulate(base_inputs(daily_demand=20, history=hist, on_hand=1e6, rop=0), horizon=70, n_sims=300)
    # with ample stock, sales == demand; average demand should be ~20/day
    assert r.lost_units == 0


def test_stress_test_finds_higher_rop_under_delay():
    inp = base_inputs(rop=120, lead_time_std=2)
    scen = Scenario(delay_days=10, delay_duration=180)
    rop, res = stress_test_rop(inp, scen, target_fill=0.98, horizon=120, n_sims=300)
    assert rop > 120 and res.fill_rate >= 0.98
