"""Monte Carlo "what-if" simulation of an (s, Q) inventory policy.

Each run simulates day-by-day: receive due orders, sample demand, sell what
is in stock (unmet demand is lost), and place an order of Q (in pack
multiples) whenever the inventory position falls to the reorder point s.
Lead times are random.

Demand is sampled by *bootstrapping* the SKU's own daily sales history
(distribution-free, keeps real lumpiness), rescaled to the forecast level so
trend and season are respected. If the data is not daily, a gamma-Poisson
(negative binomial) with matching mean and variance is used instead.

Scenarios layer shocks on top of the baseline:
  * supplier delay  - extra lead-time days on orders placed in a window
  * demand spike    - demand multiplier in a window
  * lead-time noise - multiplier on lead-time variability

All runs are vectorised across simulations with NumPy, so 1,000 x 180-day
runs for one SKU take milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Scenario:
    name: str = "Baseline"
    delay_days: float = 0.0
    delay_start: int = 0
    delay_duration: int = 0          # 0 = no delay window
    spike_multiplier: float = 1.0
    spike_start: int = 0
    spike_duration: int = 0
    lt_std_multiplier: float = 1.0

    def demand_factor(self, horizon: int) -> np.ndarray:
        f = np.ones(horizon)
        if self.spike_duration > 0 and self.spike_multiplier != 1.0:
            f[self.spike_start:self.spike_start + self.spike_duration] = self.spike_multiplier
        return f

    def extra_lead(self, horizon: int) -> np.ndarray:
        e = np.zeros(horizon)
        if self.delay_duration > 0 and self.delay_days:
            e[self.delay_start:self.delay_start + self.delay_duration] = self.delay_days
        return e


@dataclass
class SimInputs:
    daily_demand: float
    rop: float
    order_qty: float
    lead_time: float
    lead_time_std: float
    on_hand: float
    on_order: float = 0.0
    pack_size: float = 1.0
    unit_cost: float = 1.0
    unit_price: float = 1.0
    holding_rate: float = 0.24
    order_cost: float = 500.0
    history: np.ndarray | None = None   # recent daily sales for bootstrap
    period_sigma_daily: float | None = None  # fallback variance (per day)


@dataclass
class SimResult:
    fill_rate: float
    stockout_prob: float
    avg_stockout_days: float
    lost_units: float
    lost_revenue: float
    avg_on_hand: float
    holding_cost: float
    ordering_cost: float
    orders_placed: float
    total_cost: float
    percentiles: pd.DataFrame       # day x [p10, p50, p90] on-hand
    fill_rate_dist: np.ndarray

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k not in ("percentiles", "fill_rate_dist")}


def _demand_sampler(inp: SimInputs, rng: np.random.Generator, n_sims: int, horizon: int,
                    factor: np.ndarray) -> np.ndarray:
    mu = max(inp.daily_demand, 0.0)
    h = inp.history
    if h is not None and len(h) >= 28 and h.sum() > 0:
        scale = mu / h.mean()
        draws = rng.choice(h, size=(n_sims, horizon), replace=True) * scale
    else:
        var = (inp.period_sigma_daily ** 2) if inp.period_sigma_daily else mu
        var = max(var, mu * 1.01, 1e-9)
        if mu <= 0:
            return np.zeros((n_sims, horizon))
        r = mu ** 2 / (var - mu) if var > mu else 1e6
        p = r / (r + mu)
        draws = rng.negative_binomial(max(r, 1e-3), p, size=(n_sims, horizon)).astype(float)
    return draws * factor[None, :]


def simulate(inp: SimInputs, scenario: Scenario | None = None, horizon: int = 180,
             n_sims: int = 1000, seed: int = 42) -> SimResult:
    sc = scenario or Scenario()
    rng = np.random.default_rng(seed)
    factor = sc.demand_factor(horizon)
    extra = sc.extra_lead(horizon)
    demand = _demand_sampler(inp, rng, n_sims, horizon, factor)

    max_lt = int(np.ceil(inp.lead_time + extra.max() + 6 * inp.lead_time_std * sc.lt_std_multiplier)) + 2
    pipeline = np.zeros((n_sims, horizon + max_lt + 1))
    on_hand = np.full(n_sims, float(inp.on_hand))
    if inp.on_order > 0:
        arr = int(max(1, round(inp.lead_time / 2)))
        pipeline[:, min(arr, horizon)] += inp.on_order
    on_order = np.full(n_sims, float(inp.on_order))

    pack = max(inp.pack_size, 1.0)
    Q = max(np.ceil(inp.order_qty / pack) * pack, pack)
    lost = np.zeros(n_sims)
    sold = np.zeros(n_sims)
    stockout_days = np.zeros(n_sims)
    orders = np.zeros(n_sims)
    inv_sum = np.zeros(n_sims)
    traj = np.zeros((horizon, 3))

    for t in range(horizon):
        arriving = pipeline[:, t]
        on_hand += arriving
        on_order -= arriving
        d = demand[:, t]
        s = np.minimum(on_hand, d)
        short = d - s
        sold += s
        lost += short
        stockout_days += short > 1e-9
        on_hand -= s
        inv_sum += on_hand
        traj[t] = np.percentile(on_hand, [10, 50, 90])
        ip = on_hand + on_order
        need = ip <= inp.rop
        if need.any():
            # enough Q-multiples to lift the position above the reorder point
            k = np.floor((inp.rop - ip[need]) / Q) + 1
            qty = k * Q
            lt = rng.normal(inp.lead_time + extra[t], inp.lead_time_std * sc.lt_std_multiplier, size=need.sum())
            lt = np.clip(np.round(lt), 1, max_lt - 1).astype(int)
            idx = np.nonzero(need)[0]
            np.add.at(pipeline, (idx, t + lt), qty)
            on_order[need] += qty
            orders[need] += 1

    total_d = sold + lost
    fill = np.where(total_d > 0, sold / np.maximum(total_d, 1e-9), 1.0)
    avg_inv = inv_sum / horizon
    hold = avg_inv * inp.unit_cost * inp.holding_rate * horizon / 365
    ordc = orders * inp.order_cost
    margin = max(inp.unit_price - inp.unit_cost, 0)
    total = hold + ordc + lost * margin
    pct = pd.DataFrame(traj, columns=["p10", "p50", "p90"])
    pct.index.name = "day"
    return SimResult(
        fill_rate=float(sold.sum() / max(total_d.sum(), 1e-9)),
        stockout_prob=float((lost > 1e-9).mean()),
        avg_stockout_days=float(stockout_days.mean()),
        lost_units=float(lost.mean()),
        lost_revenue=float(lost.mean() * inp.unit_price),
        avg_on_hand=float(avg_inv.mean()),
        holding_cost=float(hold.mean()),
        ordering_cost=float(ordc.mean()),
        orders_placed=float(orders.mean()),
        total_cost=float(total.mean()),
        percentiles=pct,
        fill_rate_dist=fill,
    )


def stress_test_rop(inp: SimInputs, scenario: Scenario, target_fill: float = 0.97,
                    horizon: int = 180, n_sims: int = 400, seed: int = 7,
                    max_iter: int = 14) -> tuple[float, SimResult]:
    """Smallest reorder point that achieves `target_fill` under a scenario
    (bisection on the reorder point; common random numbers via fixed seed)."""
    lo = 0.0
    hi = max(inp.rop, 1.0)
    base = SimInputs(**{**inp.__dict__})
    for _ in range(12):  # grow hi until target met
        base.rop = hi
        r = simulate(base, scenario, horizon, n_sims, seed)
        if r.fill_rate >= target_fill:
            break
        lo, hi = hi, hi * 1.6 + inp.daily_demand * 3
    best = r
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        base.rop = mid
        r = simulate(base, scenario, horizon, n_sims, seed)
        if r.fill_rate >= target_fill:
            hi, best = mid, r
        else:
            lo = mid
        if hi - lo <= max(1.0, 0.01 * hi):
            break
    return hi, best


def inputs_from_policy(row: pd.Series, history: np.ndarray | None, holding_rate: float,
                       order_cost: float, sigma_period: float | None = None,
                       period_days: float = 7.0) -> SimInputs:
    return SimInputs(
        daily_demand=float(row["daily_demand"]), rop=float(row["reorder_point"]),
        order_qty=float(max(row["order_qty_lot"], row["pack_size"])),
        lead_time=float(row["lead_time_days"]), lead_time_std=float(row["lead_time_std_days"]),
        on_hand=float(row["on_hand"]), on_order=float(row["on_order"]),
        pack_size=float(row["pack_size"]), unit_cost=float(row["unit_cost"]),
        unit_price=float(row["unit_price"]), holding_rate=holding_rate, order_cost=order_cost,
        history=history,
        period_sigma_daily=(sigma_period / np.sqrt(period_days)) if sigma_period else None,
    )


def portfolio_simulation(pol: pd.DataFrame, daily: pd.DataFrame | None, scenario: Scenario,
                         holding_rate: float, order_cost: float, horizon: int = 180,
                         n_sims: int = 300, seed: int = 11, skus: list[str] | None = None,
                         sigma: pd.Series | None = None, period_days: float = 7.0) -> pd.DataFrame:
    """Run baseline and scenario for many SKUs; return a comparison table."""
    rows = []
    skus = skus or [s for s in pol.index if pol.at[s, "annual_demand"] > 0]
    for s in skus:
        r = pol.loc[s]
        h = daily[s].values if daily is not None and s in daily else None
        inp = inputs_from_policy(r, h, holding_rate, order_cost,
                                 sigma.get(s) if sigma is not None else None, period_days)
        b = simulate(inp, Scenario(), horizon, n_sims, seed)
        x = simulate(inp, scenario, horizon, n_sims, seed)
        rows.append(dict(
            sku=s, name=r["name"], abc=r["abc"],
            base_fill=b.fill_rate, scen_fill=x.fill_rate,
            base_stockout_prob=b.stockout_prob, scen_stockout_prob=x.stockout_prob,
            base_lost_rev=b.lost_revenue, scen_lost_rev=x.lost_revenue,
            base_cost=b.total_cost, scen_cost=x.total_cost,
        ))
    out = pd.DataFrame(rows).set_index("sku")
    if not out.empty:
        out["fill_drop"] = out["base_fill"] - out["scen_fill"]
        out["extra_lost_rev"] = out["scen_lost_rev"] - out["base_lost_rev"]
    return out
