"""Data loading, column mapping, validation and time-series preparation.

StockSense is built for *any* business, so it accepts messy real-world
exports (Tally, Busy, Zoho, Shopify, plain Excel) as long as they contain
three things: a date, an item identifier and a quantity sold.

Everything else (costs, lead times, stock on hand ...) lives in an optional
product master. Missing product fields are filled with sensible, clearly
flagged defaults that the user can edit in the app.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------

SALES_FIELDS: dict[str, list[str]] = {
    "date": [
        "date", "invoice date", "bill date", "order date", "transaction date",
        "txn date", "sale date", "voucher date", "posting date", "created at",
        "day",
    ],
    "sku": [
        "sku", "item code", "product code", "part no", "part number", "item id",
        "product id", "stock item", "material", "article", "item", "product",
        "item name", "product name", "variant sku",
    ],
    "quantity": [
        "quantity", "qty", "units", "units sold", "quantity sold", "qty sold",
        "sales qty", "billed qty", "sold qty", "volume", "lineitem quantity",
    ],
    "unit_price": [
        "unit price", "price", "rate", "selling price", "sale price",
        "lineitem price", "mrp",
    ],
}
REQUIRED_SALES = ["date", "sku", "quantity"]

PRODUCT_FIELDS: dict[str, list[str]] = {
    "sku": SALES_FIELDS["sku"],
    "name": ["name", "description", "item name", "product name", "title"],
    "category": ["category", "group", "stock group", "type", "department"],
    "supplier": ["supplier", "vendor", "manufacturer", "brand"],
    "unit_cost": ["unit cost", "cost", "purchase price", "cost price", "buy price", "landed cost"],
    "unit_price": ["unit price", "price", "selling price", "sale price", "rate", "mrp"],
    "lead_time_days": ["lead time days", "lead time", "lt", "lead time (days)", "delivery days"],
    "lead_time_std_days": ["lead time std days", "lead time std", "lt std", "lead time variability"],
    "moq": ["moq", "minimum order quantity", "min order qty", "min qty"],
    "pack_size": ["pack size", "case size", "pack", "carton qty", "box qty", "multiple"],
    "unit_volume": ["unit volume", "volume", "space", "storage units", "cbm", "size"],
    "on_hand": ["on hand", "stock", "closing stock", "current stock", "qty on hand", "inventory", "balance"],
    "on_order": ["on order", "open po", "incoming", "pending po", "in transit"],
}

PRODUCT_DEFAULTS: dict[str, object] = {
    "category": "Uncategorised",
    "supplier": "Default supplier",
    "lead_time_days": 14.0,
    "lead_time_std_days": 3.0,
    "moq": 1.0,
    "pack_size": 1.0,
    "unit_volume": 1.0,
    "on_hand": 0.0,
    "on_order": 0.0,
}
NUMERIC_PRODUCT_COLS = [
    "unit_cost", "unit_price", "lead_time_days", "lead_time_std_days",
    "moq", "pack_size", "unit_volume", "on_hand", "on_order",
]
PRODUCT_COLUMNS = [
    "sku", "name", "category", "supplier", "unit_cost", "unit_price",
    "lead_time_days", "lead_time_std_days", "moq", "pack_size",
    "unit_volume", "on_hand", "on_order",
]

FREQ_ALIASES = {"W": "Weekly", "M": "Monthly"}
DAYS_PER_PERIOD = {"W": 7.0, "M": 365.25 / 12.0}
PERIODS_PER_YEAR = {"W": 52.0, "M": 12.0}
SEASON_LENGTH = {"W": 52, "M": 12}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def auto_map_columns(columns: list[str], fields: dict[str, list[str]]) -> dict[str, str | None]:
    """Guess which source column feeds each target field.

    Exact (normalised) synonym matches win; then a synonym contained in the
    header. Each source column is used at most once.
    """
    normed = {c: _norm(c) for c in columns}
    used: set[str] = set()
    mapping: dict[str, str | None] = {}
    for target, synonyms in fields.items():
        syn = [_norm(s) for s in synonyms] + [_norm(target)]
        hit = next((c for c in columns if c not in used and normed[c] in syn), None)
        if hit is None:
            hit = next(
                (c for c in columns if c not in used
                 and any(len(s) > 2 and re.search(rf"\b{re.escape(s)}\b", normed[c]) for s in syn)),
                None,
            )
        mapping[target] = hit
        if hit is not None:
            used.add(hit)
    return mapping


def read_table(uploaded) -> pd.DataFrame:
    """Read a CSV / Excel file (path, bytes, or Streamlit UploadedFile)."""
    name = getattr(uploaded, "name", str(uploaded)).lower()
    if hasattr(uploaded, "getvalue"):
        buf = io.BytesIO(uploaded.getvalue())
    elif isinstance(uploaded, (bytes, bytearray)):
        buf = io.BytesIO(uploaded)
    else:
        buf = uploaded
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(buf)
    # CSV: try utf-8 then latin-1 (common for Windows / Tally exports)
    try:
        return pd.read_csv(buf)
    except UnicodeDecodeError:
        if hasattr(buf, "seek"):
            buf.seek(0)
        return pd.read_csv(buf, encoding="latin-1")


# --------------------------------------------------------------------------
# Cleaning & validation
# --------------------------------------------------------------------------

@dataclass
class ValidationReport:
    rows_in: int = 0
    rows_out: int = 0
    dropped_bad_date: int = 0
    dropped_missing_sku: int = 0
    dropped_bad_qty: int = 0
    negative_rows: int = 0
    n_skus: int = 0
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.rows_out > 0


def _to_number(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    cleaned = (
        s.astype(str)
        .str.replace(r"[,\s₹$€£]", "", regex=True)
        .str.replace(r"^\((.*)\)$", r"-\1", regex=True)  # (12) -> -12
    )
    return pd.to_numeric(cleaned, errors="coerce")


def clean_sales(
    raw: pd.DataFrame,
    mapping: dict[str, str | None],
    date_format: str = "auto",
    returns: str = "net",
) -> tuple[pd.DataFrame, ValidationReport]:
    """Standardise a raw sales table to columns date, sku, quantity[, unit_price].

    date_format: "auto", "dayfirst" (31/01/2025, common in India/UK) or
                 "monthfirst" (01/31/2025, US).
    returns:     "net" keeps negative rows (returns) so they net off sales;
                 "drop" removes them.
    """
    rep = ValidationReport(rows_in=len(raw))
    missing = [f for f in REQUIRED_SALES if not mapping.get(f)]
    if missing:
        raise ValueError(f"Missing required column mapping: {', '.join(missing)}")

    df = pd.DataFrame({k: raw[v] for k, v in mapping.items() if v and k in SALES_FIELDS})

    # Dates
    if pd.api.types.is_datetime64_any_dtype(df["date"]):
        dates = pd.to_datetime(df["date"], errors="coerce")
    else:
        if date_format == "auto":
            dates = _parse_dates_auto(df["date"])
        else:
            dates = pd.to_datetime(df["date"], errors="coerce", dayfirst=(date_format == "dayfirst"),
                                   format="mixed")
    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_localize(None)
    df["date"] = dates
    df["date"] = df["date"].dt.normalize()
    bad = df["date"].isna()
    rep.dropped_bad_date = int(bad.sum())
    df = df[~bad]

    # SKU
    df["sku"] = df["sku"].astype(str).str.strip()
    bad = df["sku"].isin(["", "nan", "None", "NaN"])
    rep.dropped_missing_sku = int(bad.sum())
    df = df[~bad]

    # Quantity
    df["quantity"] = _to_number(df["quantity"])
    bad = df["quantity"].isna()
    rep.dropped_bad_qty = int(bad.sum())
    df = df[~bad]
    neg = df["quantity"] < 0
    rep.negative_rows = int(neg.sum())
    if returns == "drop":
        df = df[~neg]

    if "unit_price" in df:
        df["unit_price"] = _to_number(df["unit_price"])

    df = df.sort_values(["date", "sku"]).reset_index(drop=True)
    rep.rows_out = len(df)
    rep.n_skus = df["sku"].nunique()
    if rep.rows_out:
        rep.start, rep.end = df["date"].min(), df["date"].max()
        span_days = (rep.end - rep.start).days
        if span_days < 180:
            rep.warnings.append(
                f"Only {span_days} days of history. Forecasts work best with 12+ months "
                "(24+ to learn yearly seasonality)."
            )
        if rep.dropped_bad_date > 0.05 * rep.rows_in:
            rep.warnings.append(
                f"{rep.dropped_bad_date} rows had unreadable dates. Try switching the date format."
            )
    return df, rep


def _parse_dates_auto(s: pd.Series) -> pd.Series:
    """Parse dates; if ambiguous, choose the reading that fails least and
    yields the most plausible (contiguous) calendar."""
    iso = pd.to_datetime(s, errors="coerce", format="ISO8601")
    if iso.notna().mean() > 0.98:
        return iso
    a = pd.to_datetime(s, errors="coerce", dayfirst=True, format="mixed")
    b = pd.to_datetime(s, errors="coerce", dayfirst=False, format="mixed")
    if a.notna().sum() != b.notna().sum():
        return a if a.notna().sum() > b.notna().sum() else b
    # Same parse rate: prefer the one with fewer distinct months jumping around
    # (a real sales log fills the calendar fairly evenly).
    def gaps(x):
        d = x.dropna().drop_duplicates().sort_values()
        return d.diff().dt.days.max() if len(d) > 1 else 0
    return a if gaps(a) <= gaps(b) else b


def build_products(
    sales: pd.DataFrame,
    products_raw: pd.DataFrame | None = None,
    mapping: dict[str, str | None] | None = None,
    default_margin: float = 0.25,
) -> tuple[pd.DataFrame, list[str]]:
    """Return a complete product master for every SKU seen in sales.

    Missing values are filled with defaults; the list of notes explains which
    defaults were applied so the UI can show them.
    """
    notes: list[str] = []
    skus = pd.DataFrame({"sku": sorted(sales["sku"].unique())})

    if products_raw is not None and mapping:
        p = pd.DataFrame({k: products_raw[v] for k, v in mapping.items() if v})
        p["sku"] = p["sku"].astype(str).str.strip()
        p = p.drop_duplicates("sku", keep="last")
        for c in NUMERIC_PRODUCT_COLS:
            if c in p:
                p[c] = _to_number(p[c])
        prod = skus.merge(p, on="sku", how="left")
        unmatched = prod["sku"].isin(p["sku"]).eq(False).sum()
        if unmatched:
            notes.append(f"{unmatched} SKUs in sales were not in the product master and use defaults.")
    else:
        prod = skus.copy()
        notes.append("No product master supplied: costs, lead times and stock use defaults. "
                     "Edit them on the Data page for accurate recommendations.")

    for c in PRODUCT_COLUMNS:
        if c not in prod:
            prod[c] = np.nan

    prod["name"] = prod["name"].fillna(prod["sku"]).astype(str)

    # Price: from product master, else median observed selling price
    if "unit_price" in sales:
        med = sales.loc[sales["quantity"] > 0].groupby("sku")["unit_price"].median()
        prod["unit_price"] = prod["unit_price"].fillna(prod["sku"].map(med))
    if prod["unit_price"].isna().any():
        if prod["unit_cost"].notna().any():
            prod["unit_price"] = prod["unit_price"].fillna(prod["unit_cost"] / (1 - default_margin))
        n = prod["unit_price"].isna().sum()
        if n:
            notes.append(f"{n} SKUs have no price; assumed 100 per unit.")
            prod["unit_price"] = prod["unit_price"].fillna(100.0)

    n = prod["unit_cost"].isna().sum()
    if n:
        notes.append(f"{n} SKUs have no unit cost; assumed {int(default_margin*100)}% gross margin.")
        prod["unit_cost"] = prod["unit_cost"].fillna(prod["unit_price"] * (1 - default_margin))

    for c, v in PRODUCT_DEFAULTS.items():
        n = prod[c].isna().sum()
        if n and products_raw is not None and c in ("on_hand", "lead_time_days"):
            notes.append(f"{n} SKUs missing '{c}', set to {v}.")
        prod[c] = prod[c].fillna(v)

    for c in NUMERIC_PRODUCT_COLS:
        prod[c] = prod[c].astype(float)
    prod["moq"] = prod["moq"].clip(lower=0)
    prod["pack_size"] = prod["pack_size"].clip(lower=1)
    prod["lead_time_days"] = prod["lead_time_days"].clip(lower=0)
    prod["lead_time_std_days"] = prod["lead_time_std_days"].clip(lower=0)
    prod["unit_volume"] = prod["unit_volume"].clip(lower=0)
    return prod[PRODUCT_COLUMNS].reset_index(drop=True), notes


# --------------------------------------------------------------------------
# Time-series preparation
# --------------------------------------------------------------------------

def period_start(dates: pd.Series, freq: str) -> pd.Series:
    if freq == "W":
        return dates.dt.to_period("W-SUN").dt.start_time  # Monday-start weeks
    if freq == "M":
        return dates.dt.to_period("M").dt.start_time
    raise ValueError(f"Unsupported frequency {freq!r}")


def build_series(sales: pd.DataFrame, freq: str = "W", drop_partial: bool = True) -> pd.DataFrame:
    """Aggregate transactions to a dense period x SKU matrix (zeros filled).

    Partial first/last periods are dropped so a half-finished week does not
    look like a demand collapse - a classic small-business forecasting bug.
    Negative period totals (net returns) are clipped to zero.
    """
    df = sales[["date", "sku", "quantity"]].copy()
    df["period"] = period_start(df["date"], freq)
    wide = df.pivot_table(index="period", columns="sku", values="quantity", aggfunc="sum", fill_value=0.0)

    step = pd.offsets.Week(weekday=0) if freq == "W" else pd.offsets.MonthBegin()
    full_idx = pd.date_range(wide.index.min(), wide.index.max(), freq=step)
    wide = wide.reindex(full_idx, fill_value=0.0)

    if drop_partial and len(wide) > 2:
        first_date, last_date = sales["date"].min(), sales["date"].max()
        first_p = wide.index[0]
        last_p = wide.index[-1]
        last_end = (last_p + step) - pd.Timedelta(days=1)
        # Allow trailing closed days (e.g. Sunday) - partial only if >1 day missing
        if (last_end - last_date).days > (1 if freq == "W" else 2):
            wide = wide.iloc[:-1]
        if (first_date - first_p).days > (1 if freq == "W" else 2):
            wide = wide.iloc[1:]

    wide.index.name = "period"
    wide.columns.name = None
    return wide.clip(lower=0).astype(float)


def daily_matrix(sales: pd.DataFrame, last_days: int | None = 365) -> pd.DataFrame:
    """Dense day x SKU matrix of net daily sales (for simulation bootstrap)."""
    d = sales.pivot_table(index="date", columns="sku", values="quantity", aggfunc="sum", fill_value=0.0)
    idx = pd.date_range(d.index.min(), d.index.max(), freq="D")
    d = d.reindex(idx, fill_value=0.0).clip(lower=0)
    if last_days:
        d = d.iloc[-last_days:]
    return d


def is_daily_granular(sales: pd.DataFrame) -> bool:
    """True if transactions are recorded at (roughly) daily resolution."""
    d = pd.Series(sales["date"].drop_duplicates().sort_values())
    if len(d) < 30:
        return False
    return d.diff().dt.days.median() <= 3


def templates() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Blank CSV templates users can download and fill in."""
    sales = pd.DataFrame({
        "date": ["2025-04-01", "2025-04-01", "2025-04-02"],
        "sku": ["SKU-001", "SKU-002", "SKU-001"],
        "quantity": [12, 3, 5],
        "unit_price": [250.0, 1200.0, 250.0],
    })
    products = pd.DataFrame({
        "sku": ["SKU-001", "SKU-002"],
        "name": ["Example item A", "Example item B"],
        "category": ["Category 1", "Category 2"],
        "supplier": ["Supplier X", "Supplier Y"],
        "unit_cost": [180.0, 900.0],
        "unit_price": [250.0, 1200.0],
        "lead_time_days": [14, 30],
        "lead_time_std_days": [3, 7],
        "moq": [10, 1],
        "pack_size": [10, 1],
        "unit_volume": [0.5, 2.0],
        "on_hand": [40, 6],
        "on_order": [0, 0],
    })
    return sales, products
