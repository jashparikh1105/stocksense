"""Realistic synthetic datasets for demos and testing.

Two business profiles are included:

* ``electrical`` - a B2B electrical/metering distributor (current
  transformers, panel meters, accessories). Demand is lumpy: a few large
  project orders, intermittent slow movers, closed on Sundays, a strong
  Indian financial-year-end (March) push and a monsoon slowdown.
* ``retail`` - a neighbourhood general store. High-volume daily demand,
  weekend uplift, festival (Diwali) peaks and occasional promotions.

The generator is deterministic for a given seed, so tests and screenshots
are reproducible.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_END = "2026-11-22"  # a Sunday, so the last week is complete


def _electrical_catalogue(rng: np.random.Generator) -> list[dict]:
    items: list[dict] = []
    # Resin-cast and ring-type current transformers across primary ratings.
    ratios = [50, 100, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000]
    # popularity peaks around 100-400 A, tails off for very high ratings
    pop = {50: 0.6, 100: 1.6, 150: 1.0, 200: 1.8, 300: 1.4, 400: 1.2, 600: 0.8,
           800: 0.5, 1000: 0.4, 1500: 0.2, 2000: 0.12, 3000: 0.06}
    for r in ratios:
        base_cost = 380 + 0.55 * r
        items.append(dict(
            sku=f"CT-RC-{r}-5", name=f"Resin cast CT {r}/5A, Cl 1.0, 5VA",
            category="Current transformers", supplier="Supplier A (CT manufacturer)",
            unit_cost=round(base_cost, 0), margin=0.32,
            orders_per_week=2.2 * pop[r], mean_order=6 if r <= 400 else 3,
            lead_time_days=21, lead_time_std_days=5, moq=5 if r <= 600 else 1,
            pack_size=5 if r <= 600 else 1, unit_volume=1.2 if r <= 600 else 2.5,
        ))
    for r in [100, 200, 400, 600, 800, 1000, 1600, 2000]:
        items.append(dict(
            sku=f"CT-TW-{r}-5", name=f"Ring type (tape wound) CT {r}/5A, Cl 0.5",
            category="Current transformers", supplier="Supplier A (CT manufacturer)",
            unit_cost=round(520 + 0.7 * r, 0), margin=0.30,
            orders_per_week=0.8 * pop.get(r, 0.3), mean_order=4,
            lead_time_days=28, lead_time_std_days=7, moq=1, pack_size=1, unit_volume=2.0,
        ))
    for r in [100, 400, 1000]:
        items.append(dict(
            sku=f"CT-PR-{r}-5P10", name=f"Protection CT {r}/5A, 5P10, 10VA",
            category="Current transformers", supplier="Supplier A (CT manufacturer)",
            unit_cost=round(900 + 0.9 * r, 0), margin=0.34,
            orders_per_week=0.25, mean_order=3,
            lead_time_days=35, lead_time_std_days=8, moq=1, pack_size=1, unit_volume=2.5,
        ))
    meters = [
        ("MTR-AMM-96", "Digital ammeter 96x96 mm", 650, 2.4, 4),
        ("MTR-VLT-96", "Digital voltmeter 96x96 mm", 620, 1.8, 4),
        ("MTR-MFM-3P", "Multifunction meter, 3-phase, RS485", 3200, 0.9, 2),
        ("MTR-KWH-3P", "3-phase kWh energy meter, CT operated", 2600, 0.7, 2),
        ("MTR-PFC-6", "Power factor controller, 6-stage", 4800, 0.25, 1),
    ]
    for sku, name, cost, opw, mo in meters:
        items.append(dict(
            sku=sku, name=name, category="Panel meters", supplier="Supplier B (meter OEM)",
            unit_cost=cost, margin=0.22, orders_per_week=opw, mean_order=mo,
            lead_time_days=14, lead_time_std_days=4, moq=1, pack_size=1, unit_volume=0.8,
        ))
    acc = [
        ("ACC-ASS-7P", "Ammeter selector switch, 7-position", 210, 2.0, 6, 10),
        ("ACC-VSS-7P", "Voltmeter selector switch, 7-position", 200, 1.6, 6, 10),
        ("ACC-CTSL-4", "CT shorting link, 4-way terminal", 95, 2.6, 12, 25),
        ("ACC-IND-LED", "LED indicator lamp 22 mm (R/Y/B)", 38, 3.5, 30, 50),
        ("ACC-FUSE-2A", "Fuse holder with 2A fuse, panel", 60, 1.4, 20, 20),
    ]
    for sku, name, cost, opw, mo, pack in acc:
        items.append(dict(
            sku=sku, name=name, category="Accessories", supplier="Supplier C (accessories)",
            unit_cost=cost, margin=0.40, orders_per_week=opw, mean_order=mo,
            lead_time_days=7, lead_time_std_days=2, moq=pack, pack_size=pack, unit_volume=0.1,
        ))
    return items


def _retail_catalogue(rng: np.random.Generator) -> list[dict]:
    rows = [
        # sku, name, category, supplier, cost, margin, daily mean, LT, pack, vol
        ("GR-RICE-5", "Basmati rice 5 kg", "Staples", "Wholesaler 1", 420, 0.12, 9, 3, 10, 6),
        ("GR-ATTA-10", "Wheat flour (atta) 10 kg", "Staples", "Wholesaler 1", 380, 0.10, 11, 3, 5, 12),
        ("GR-SUGAR-1", "Sugar 1 kg", "Staples", "Wholesaler 1", 42, 0.10, 22, 3, 25, 1.1),
        ("GR-DAL-1", "Toor dal 1 kg", "Staples", "Wholesaler 1", 135, 0.12, 14, 3, 20, 1.1),
        ("GR-OIL-1", "Sunflower oil 1 L", "Staples", "Wholesaler 2", 128, 0.09, 18, 4, 12, 1.1),
        ("GR-SALT-1", "Iodised salt 1 kg", "Staples", "Wholesaler 1", 20, 0.20, 12, 3, 25, 1.0),
        ("BV-TEA-250", "Tea leaves 250 g", "Beverages", "Distributor A", 115, 0.14, 10, 5, 24, 0.4),
        ("BV-COF-100", "Instant coffee 100 g", "Beverages", "Distributor A", 260, 0.15, 3, 5, 12, 0.2),
        ("SN-BISC-P", "Glucose biscuits (pack)", "Snacks", "Distributor B", 8, 0.20, 45, 4, 48, 0.1),
        ("SN-CHIP-L", "Potato chips, large", "Snacks", "Distributor B", 38, 0.22, 20, 4, 30, 0.6),
        ("SN-NAMK-400", "Namkeen mix 400 g", "Snacks", "Distributor B", 82, 0.20, 8, 4, 20, 0.5),
        ("PC-SOAP-4", "Bath soap, 4-pack", "Personal care", "Distributor C", 140, 0.16, 7, 6, 12, 0.5),
        ("PC-SHMP-340", "Shampoo 340 ml", "Personal care", "Distributor C", 210, 0.18, 4, 6, 12, 0.4),
        ("PC-TPST-150", "Toothpaste 150 g", "Personal care", "Distributor C", 88, 0.16, 9, 6, 24, 0.2),
        ("HC-DET-1", "Detergent powder 1 kg", "Home care", "Distributor C", 105, 0.14, 10, 6, 20, 1.2),
        ("HC-DISH-500", "Dishwash liquid 500 ml", "Home care", "Distributor C", 95, 0.18, 6, 6, 24, 0.6),
        ("FS-GHEE-1", "Ghee 1 L", "Festive", "Wholesaler 2", 560, 0.10, 2.5, 4, 6, 1.1),
        ("FS-DRYF-500", "Dry fruits gift box 500 g", "Festive", "Wholesaler 2", 480, 0.25, 0.6, 7, 6, 1.5),
        ("DY-MILK-500", "Toned milk 500 ml", "Dairy", "Dairy co-op", 26, 0.08, 60, 1, 24, 0.5),
        ("DY-PANR-200", "Paneer 200 g", "Dairy", "Dairy co-op", 80, 0.15, 9, 1, 10, 0.25),
    ]
    out = []
    for sku, name, cat, sup, cost, m, dm, lt, pack, vol in rows:
        out.append(dict(sku=sku, name=name, category=cat, supplier=sup, unit_cost=cost, margin=m,
                        daily_mean=dm, lead_time_days=lt, lead_time_std_days=max(1, lt * 0.3),
                        moq=pack, pack_size=pack, unit_volume=vol))
    return out


def _diwali_dates(years) -> list[pd.Timestamp]:
    known = {2022: "2022-10-24", 2023: "2023-11-12", 2024: "2024-10-31",
             2025: "2025-10-20", 2026: "2026-11-08", 2027: "2027-10-29"}
    return [pd.Timestamp(known[y]) for y in years if y in known]


def generate_dataset(
    profile: str = "electrical",
    years: float = 3.0,
    end: str = DEFAULT_END,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (sales, products) for a synthetic business.

    sales:    date, sku, quantity, unit_price (one row per SKU per day with sales)
    products: full product master incl. current stock and open orders
    """
    rng = np.random.default_rng(seed)
    end_ts = pd.Timestamp(end)
    days = pd.date_range(end_ts - pd.Timedelta(days=int(365.25 * years)) + pd.Timedelta(days=1), end_ts, freq="D")
    n = len(days)
    t_years = np.arange(n) / 365.25
    doy = days.dayofyear.values
    month = days.month.values
    dow = days.dayofweek.values

    if profile == "electrical":
        cat = _electrical_catalogue(rng)
        # FY-end push in Feb/March, construction peak Jan-May, monsoon dip Jul-Sep
        month_factor = np.array([0, 1.10, 1.25, 1.45, 1.05, 1.0, 0.95, 0.78, 0.75, 0.85, 0.95, 0.92, 1.0])[month]
        dow_factor = np.where(dow == 6, 0.0, np.where(dow == 5, 0.7, 1.0))  # closed Sunday
        trend = 1.0 + 0.09 * t_years
        diwali = np.ones(n)
        for d in _diwali_dates(range(days[0].year, days[-1].year + 1)):
            diwali[(days >= d - pd.Timedelta(days=2)) & (days <= d + pd.Timedelta(days=3))] = 0.15
        season = month_factor * dow_factor * trend * diwali

        rows = []
        for it in cat:
            lam = it["orders_per_week"] / 6.0 * season  # 6 trading days
            n_orders = rng.poisson(lam)
            qty = np.zeros(n)
            idx = np.nonzero(n_orders)[0]
            for i in idx:
                # order sizes: negative binomial around mean_order, occasional project order
                k = n_orders[i]
                sizes = rng.negative_binomial(2, 2 / (2 + it["mean_order"]), size=k) + 1
                project = rng.random(k) < 0.03
                sizes = np.where(project, sizes * rng.integers(4, 10, size=k), sizes)
                qty[i] = sizes.sum()
            price = it["unit_cost"] / (1 - it["margin"])
            price_path = price * (1 + 0.05 * np.floor(t_years))  # yearly 5% price revision
            for i in np.nonzero(qty)[0]:
                rows.append((days[i], it["sku"], float(qty[i]), round(float(price_path[i]), 2)))
        sales = pd.DataFrame(rows, columns=["date", "sku", "quantity", "unit_price"])

    elif profile == "retail":
        cat = _retail_catalogue(rng)
        dow_factor = np.array([0.92, 0.9, 0.93, 0.97, 1.05, 1.18, 1.25])[dow]
        yearly = 1 + 0.06 * np.sin(2 * np.pi * (doy - 80) / 365.25)
        trend = 1.0 + 0.05 * t_years
        diwali_days = _diwali_dates(range(days[0].year, days[-1].year + 1))
        rows = []
        for it in cat:
            festive_boost = 3.5 if it["category"] == "Festive" else 1.35
            fest = np.ones(n)
            for d in diwali_days:
                w = (days >= d - pd.Timedelta(days=14)) & (days <= d + pd.Timedelta(days=1))
                fest[w] = festive_boost
            promo = np.ones(n)
            for _ in range(int(years * 3)):
                s = rng.integers(0, n - 10)
                promo[s:s + rng.integers(5, 11)] = rng.uniform(1.4, 1.9)
            mu = it["daily_mean"] * dow_factor * yearly * trend * fest * promo
            disp = 4.0
            q = rng.negative_binomial(disp, disp / (disp + mu))
            # occasional stock-outs in history (zero sales days) for realism
            q = np.where(rng.random(n) < 0.01, 0, q)
            price = it["unit_cost"] / (1 - it["margin"])
            price_path = price * (1 + 0.04 * np.floor(t_years))
            for i in np.nonzero(q)[0]:
                rows.append((days[i], it["sku"], float(q[i]), round(float(price_path[i]), 2)))
        sales = pd.DataFrame(rows, columns=["date", "sku", "quantity", "unit_price"])
    else:
        raise ValueError(f"Unknown profile {profile!r}")

    # A sprinkle of customer returns (negative lines) like real ledgers
    ret_idx = rng.choice(len(sales), size=max(1, len(sales) // 400), replace=False)
    returns = sales.iloc[ret_idx].copy()
    returns["quantity"] = -np.maximum(1, np.floor(returns["quantity"] * 0.3))
    returns["date"] = returns["date"] + pd.to_timedelta(rng.integers(1, 6, len(returns)), unit="D")
    returns = returns[returns["date"] <= end_ts]
    sales = pd.concat([sales, returns]).sort_values(["date", "sku"]).reset_index(drop=True)

    # Product master with current stock positions (a realistic mix of
    # under-stocked, healthy and over-stocked items).
    last90 = sales[sales["date"] > end_ts - pd.Timedelta(days=90)].groupby("sku")["quantity"].sum() / 90
    prods = []
    for it in cat:
        d = max(float(last90.get(it["sku"], 0.0)), 0.01)
        lt = it["lead_time_days"]
        base = lt + (21 if profile == "electrical" else 10)
        mult = [0.5, 1.1, 1.6, 2.4, 4.5] if profile == "electrical" else [0.3, 0.8, 1.3, 2.2, 6.0]
        cover_days = rng.choice(mult, p=[0.17, 0.2, 0.3, 0.21, 0.12]) * base
        on_hand = np.floor(d * cover_days / it["pack_size"]) * it["pack_size"]
        on_order = it["pack_size"] * np.ceil(d * lt / it["pack_size"]) if rng.random() < 0.2 else 0.0
        prods.append(dict(
            sku=it["sku"], name=it["name"], category=it["category"], supplier=it["supplier"],
            unit_cost=float(it["unit_cost"] * (1 + 0.05 * np.floor(years - 1e-9))),
            unit_price=round(float(it["unit_cost"] / (1 - it["margin"]) * (1 + 0.05 * np.floor(years - 1e-9))), 2),
            lead_time_days=float(lt), lead_time_std_days=float(it["lead_time_std_days"]),
            moq=float(it["moq"]), pack_size=float(it["pack_size"]), unit_volume=float(it["unit_volume"]),
            on_hand=float(on_hand), on_order=float(on_order),
        ))
    products = pd.DataFrame(prods)
    return sales, products


PROFILES = {
    "electrical": "Electrical distributor (current transformers, meters) - B2B, lumpy demand",
    "retail": "Neighbourhood general store - high-volume daily demand",
}
