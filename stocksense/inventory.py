"""Inventory policy: ABC/XYZ classification, safety stock, reorder point,
EOQ, recommended order quantities and stock health.

Policy is a continuous-review (s, Q) system - "when inventory position
falls to the reorder point s, order Q" - with an optional review period for
businesses that only place orders on a fixed day.

Key formulas (d = daily demand, L = lead time in days, R = review period):

    sigma_LTD  = sqrt( (L+R) * sigma_d^2  +  d^2 * sigma_L^2 )
    SS         = z(CSL) * sigma_LTD
    ROP        = d * (L+R) + SS
    EOQ        = sqrt( 2 * D_annual * S / (h * c) )
    fill rate  = 1 - sigma_LTD * G(z) / Q      (G = standard normal loss fn)

sigma_d comes from the forecast model's hold-out RMSE, so a product the
model forecasts badly automatically gets more safety stock.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm

from .data import DAYS_PER_PERIOD, PERIODS_PER_YEAR


@dataclass
class PolicySettings:
    service_levels: dict[str, float] = field(default_factory=lambda: {"A": 0.97, "B": 0.95, "C": 0.90})
    holding_rate: float = 0.24        # annual holding cost as share of unit cost
    order_cost: float = 500.0         # fixed cost per purchase order line
    review_period_days: float = 0.0   # 0 = continuous review
    abc_cutoffs: tuple[float, float] = (0.80, 0.95)
    xyz_cutoffs: tuple[float, float] = (0.5, 1.0)
    overstock_cover_days: float = 120.0  # days of cover above which stock is flagged


def round_up_to_pack(q: np.ndarray, pack: np.ndarray, moq: np.ndarray) -> np.ndarray:
    """Round positive order quantities up to pack multiples and at least MOQ."""
    q = np.asarray(q, float)
    pack = np.maximum(np.asarray(pack, float), 1)
    moq = np.asarray(moq, float)
    out = np.where(q > 0, np.ceil(np.maximum(q, moq) / pack) * pack, 0.0)
    return out


def abc_xyz(history: pd.DataFrame, products: pd.DataFrame, cutoffs=(0.80, 0.95),
            xyz_cutoffs=(0.5, 1.0), last_periods: int | None = 52) -> pd.DataFrame:
    """ABC by annual consumption value (Pareto), XYZ by demand variability (CV)."""
    h = history.iloc[-last_periods:] if last_periods else history
    price = products.set_index("sku")["unit_price"].reindex(h.columns).fillna(0)
    value = h.sum() * price
    order = value.sort_values(ascending=False)
    share = order.cumsum() / max(order.sum(), 1e-9)
    # an item is A if the cumulative share *before* it is under the cutoff
    prev = share.shift(1, fill_value=0)
    abc = pd.Series(np.where(prev < cutoffs[0], "A", np.where(prev < cutoffs[1], "B", "C")), index=order.index)
    mean = h.mean()
    cv = (h.std(ddof=0) / mean.replace(0, np.nan)).fillna(np.inf)
    xyz = pd.Series(np.where(cv <= xyz_cutoffs[0], "X", np.where(cv <= xyz_cutoffs[1], "Y", "Z")), index=h.columns)
    out = pd.DataFrame({
        "annual_value": value, "value_share": value / max(value.sum(), 1e-9),
        "abc": abc.reindex(h.columns), "cv": cv, "xyz": xyz,
    })
    out["segment"] = out["abc"] + out["xyz"]
    return out


def _daily_demand_over(forecast: pd.Series, days: float, period_days: float) -> float:
    """Expected demand over the next `days`, integrating the period forecast."""
    if days <= 0:
        return 0.0
    vals = forecast.values / period_days  # daily rate per future period
    full = int(days // period_days)
    frac = days / period_days - full
    if full >= len(vals):
        return float(vals.sum() * period_days + vals[-1] * (days - len(vals) * period_days))
    return float(vals[:full].sum() * period_days + (vals[full] * frac * period_days if full < len(vals) else 0))


def compute_policy(fc, products: pd.DataFrame, settings: PolicySettings | None = None) -> pd.DataFrame:
    """Build the per-SKU inventory policy table from a ForecastResult."""
    st = settings or PolicySettings()
    freq = fc.config.freq
    pdays = DAYS_PER_PERIOD[freq]
    ppy = PERIODS_PER_YEAR[freq]

    p = products.set_index("sku").reindex(fc.history.columns)
    cls = abc_xyz(fc.history, products, st.abc_cutoffs, st.xyz_cutoffs,
                  last_periods=int(ppy))

    rows = []
    for sku in fc.history.columns:
        pr = p.loc[sku]
        f = fc.forecast[sku]
        mu_period = float(f.mean())
        d = mu_period / pdays                      # daily demand (avg over horizon)
        D = mu_period * ppy                        # annualised demand
        L = float(pr["lead_time_days"])
        sL = float(pr["lead_time_std_days"])
        R = float(st.review_period_days)
        sigma_p = float(fc.best.loc[sku, "rmse"])
        sigma_p = max(sigma_p, np.sqrt(max(mu_period, 0)) * 0.5)  # floor: avoid zero SS
        sigma_d2 = sigma_p ** 2 / pdays
        protect = L + R
        ltd = _daily_demand_over(f, protect, pdays)  # seasonality-aware lead-time demand
        sigma_ltd = float(np.sqrt(protect * sigma_d2 + (ltd / max(protect, 1e-9)) ** 2 * sL ** 2))
        abc = cls.loc[sku, "abc"]
        csl = float(st.service_levels.get(abc, 0.95))
        z = float(norm.ppf(csl))
        ss = z * sigma_ltd
        rop = ltd + ss

        c = float(pr["unit_cost"])
        H = st.holding_rate * c
        eoq = float(np.sqrt(2 * D * st.order_cost / H)) if D > 0 and H > 0 else 0.0
        eoq_r = float(round_up_to_pack([max(eoq, 1e-9)], [pr["pack_size"]], [pr["moq"]])[0]) if D > 0 else 0.0

        on_hand = float(pr["on_hand"])
        on_order = float(pr["on_order"])
        ip = on_hand + on_order
        need = ip <= rop and D > 0
        order_up_to = rop + eoq_r
        raw_q = order_up_to - ip if need else 0.0
        q = float(round_up_to_pack([raw_q], [pr["pack_size"]], [pr["moq"]])[0])

        g = norm.pdf(z) - z * (1 - norm.cdf(z))  # standard normal loss G(z)
        fill = 1 - sigma_ltd * g / eoq_r if eoq_r > 0 else np.nan
        cover = on_hand / d if d > 0 else np.inf
        if D <= 0:
            status = "No demand"
        elif ip <= rop:
            status = "Reorder now"
        elif ip <= rop + 0.25 * eoq_r:
            status = "Reorder soon"
        elif cover > st.overstock_cover_days and on_hand > rop + eoq_r:
            status = "Overstock"
        else:
            status = "Healthy"
        excess = max(0.0, on_hand - (rop + eoq_r)) if status == "Overstock" else 0.0
        stockout_in = (on_hand - 0) / d if d > 0 else np.inf

        rows.append(dict(
            sku=sku, name=pr["name"], category=pr["category"], supplier=pr["supplier"],
            abc=abc, xyz=cls.loc[sku, "xyz"], segment=cls.loc[sku, "segment"],
            model=fc.best.loc[sku, "model"], service_level=csl, z=z,
            daily_demand=d, annual_demand=D, lead_time_days=L, lead_time_std_days=sL,
            lead_time_demand=ltd, sigma_ltd=sigma_ltd, safety_stock=ss, reorder_point=rop,
            eoq=eoq, order_qty_lot=eoq_r, on_hand=on_hand, on_order=on_order,
            inventory_position=ip, order_qty=q, order_value=q * c,
            unit_cost=c, unit_price=float(pr["unit_price"]), pack_size=float(pr["pack_size"]),
            moq=float(pr["moq"]), unit_volume=float(pr["unit_volume"]),
            expected_fill_rate=fill, days_of_cover=cover, days_to_stockout=stockout_in,
            stock_value=on_hand * c, excess_units=excess, excess_value=excess * c,
            annual_holding_cost=(ss + eoq_r / 2) * H,
            annual_order_cost=(D / eoq_r * st.order_cost) if eoq_r > 0 else 0.0,
            status=status,
        ))
    return pd.DataFrame(rows).set_index("sku")


def policy_summary(pol: pd.DataFrame) -> dict:
    """Headline KPIs for dashboards."""
    return dict(
        skus=len(pol),
        reorder_now=int((pol["status"] == "Reorder now").sum()),
        reorder_soon=int((pol["status"] == "Reorder soon").sum()),
        overstock=int((pol["status"] == "Overstock").sum()),
        stock_value=float(pol["stock_value"].sum()),
        excess_value=float(pol["excess_value"].sum()),
        order_value=float(pol["order_value"].sum()),
        safety_stock_value=float((pol["safety_stock"] * pol["unit_cost"]).sum()),
        annual_cost=float((pol["annual_holding_cost"] + pol["annual_order_cost"]).sum()),
        at_risk_7d=int(((pol["days_to_stockout"] < 7) & (pol["annual_demand"] > 0)).sum()),
    )
