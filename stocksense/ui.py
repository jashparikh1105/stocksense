"""Shared Streamlit helpers: session state, caching, theme and formatting."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from .data import DAYS_PER_PERIOD, build_series, daily_matrix, is_daily_granular
from .forecasting import ForecastConfig, run_forecast
from .inventory import PolicySettings, compute_policy

# ---------------------------------------------------------------- palette
# Validated categorical palette (fixed order, never cycled) + reserved status colours.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
STATUS = {
    "Reorder now": ("#dc3c3d", "🔴"),
    "Reorder soon": ("#fbb315", "🟠"),
    "Healthy": ("#0aac23", "🟢"),
    "Overstock": ("#6a4ce2", "🟣"),
    "No demand": ("#9c9c9c", "⚪"),
}
CURRENCIES = {"₹ INR": "₹", "$ USD": "$", "€ EUR": "€", "£ GBP": "£", "AED": "AED ", "None": ""}

pio.templates["stocksense"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Inter, system-ui, sans-serif", color=INK, size=13),
    colorway=SERIES,
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor=GRID, linecolor=GRID, zeroline=False, tickfont=dict(color=INK2), title_font=dict(color=INK2)),
    yaxis=dict(gridcolor=GRID, linecolor=GRID, zeroline=False, tickfont=dict(color=INK2), title_font=dict(color=INK2)),
    legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0, font=dict(color=INK2)),
    title=dict(font=dict(size=15, color=INK), x=0, xanchor="left"),
    margin=dict(l=10, r=10, t=50, b=10),
    hoverlabel=dict(bgcolor="white", font_color=INK, bordercolor=GRID),
    bargap=0.25,
))
pio.templates.default = "plotly+stocksense"

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
[data-testid="stMetricValue"] {font-size: 1.6rem;}
.ss-hero h1 {font-size: 2.4rem; margin-bottom: .2rem;}
.ss-hero p {color: #555; font-size: 1.08rem;}
.ss-card {border: 1px solid #e7e7e7; border-radius: 12px; padding: 1rem 1.1rem; height: 100%; background: #fff;}
.ss-card h4 {margin: 0 0 .35rem 0;}
.ss-card p {color: #555; margin: 0; font-size: .95rem;}
.ss-pill {display:inline-block; padding:2px 10px; border-radius:999px; background:#eef4fd; color:#1b64be; font-size:.8rem; margin-right:6px;}
</style>
"""


def setup_page():
    st.markdown(CSS, unsafe_allow_html=True)
    _sidebar()


def _sidebar():
    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        cur_label = st.selectbox("Currency", list(CURRENCIES), index=list(CURRENCIES).index(
            st.session_state.get("currency_label", "₹ INR")), key="currency_label")
        st.session_state["currency"] = CURRENCIES[cur_label]
        st.text_input("Business name (for POs)", key="business_name",
                      value=st.session_state.get("business_name", "My Business"))
        if has_data():
            st.caption(f"📂 **{st.session_state.get('dataset_name', 'Your data')}**  \n"
                       f"{st.session_state['sales']['sku'].nunique()} SKUs · "
                       f"{st.session_state['sales']['date'].min():%b %Y} to "
                       f"{st.session_state['sales']['date'].max():%b %Y}")
        st.divider()
        st.caption("StockSense v1.0 · open source · [GitHub](https://github.com/)")


# ---------------------------------------------------------------- formatting
def cur() -> str:
    return st.session_state.get("currency", "₹")


def money(x: float, decimals: int = 0) -> str:
    """Compact money, Indian-style lakh/crore for ₹, K/M otherwise."""
    if x is None or not np.isfinite(x):
        return "-"
    c = cur()
    a = abs(x)
    if c == "₹":
        if a >= 1e7:
            return f"₹{x / 1e7:,.2f} Cr"
        if a >= 1e5:
            return f"₹{x / 1e5:,.2f} L"
        return f"₹{x:,.{decimals}f}"
    if a >= 1e6:
        return f"{c}{x / 1e6:,.2f}M"
    if a >= 1e4:
        return f"{c}{x / 1e3:,.1f}K"
    return f"{c}{x:,.{decimals}f}"


def pct(x: float, d: int = 1) -> str:
    return "-" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def status_label(s: str) -> str:
    return f"{STATUS.get(s, ('', '•'))[1]} {s}"


# ---------------------------------------------------------------- state
def has_data() -> bool:
    return "sales" in st.session_state and "products" in st.session_state


def set_dataset(sales: pd.DataFrame, products: pd.DataFrame, name: str):
    st.session_state["sales"] = sales
    st.session_state["products"] = products
    st.session_state["dataset_name"] = name
    for k in ("opt_result", "opt_settings"):
        st.session_state.pop(k, None)


def require_data():
    if not has_data():
        st.info("No data loaded yet. Load a demo dataset or upload your own sales file to begin.")
        c1, c2 = st.columns(2)
        if c1.button("⚡ Load demo data (electrical distributor)", type="primary", width="stretch"):
            load_demo("electrical")
            st.rerun()
        c2.page_link("views/data.py", label="📥 Upload my data", width="stretch")
        st.stop()


@st.cache_data(show_spinner=False)
def _demo(profile: str):
    from .synth import generate_dataset
    return generate_dataset(profile)


def load_demo(profile: str):
    from .synth import PROFILES
    sales, products = _demo(profile)
    set_dataset(sales.copy(), products.copy(), f"Demo: {PROFILES[profile].split(' - ')[0]}")


def fc_config() -> ForecastConfig:
    d = st.session_state.get("fc_cfg")
    return ForecastConfig(**d) if d else ForecastConfig()


def policy_settings() -> PolicySettings:
    d = st.session_state.get("policy_cfg")
    return PolicySettings(**d) if d else PolicySettings()


@st.cache_data(show_spinner=False, max_entries=6)
def _series(sales: pd.DataFrame, freq: str) -> pd.DataFrame:
    return build_series(sales, freq)


@st.cache_data(show_spinner=False, max_entries=6)
def _forecast(history: pd.DataFrame, cfg_dict: dict):
    return run_forecast(history, ForecastConfig(**cfg_dict))


def get_history() -> pd.DataFrame:
    return _series(st.session_state["sales"], fc_config().freq)


def get_forecast():
    """Forecast for current data/settings (cached; shows progress on first run)."""
    cfg = fc_config()
    hist = get_history()
    if len(hist) < 12:
        st.error(f"Only {len(hist)} complete periods of history. Need at least 12 "
                 f"({'weeks' if cfg.freq == 'W' else 'months'}). Try weekly frequency or add more data.")
        st.stop()
    with st.spinner("Back-testing 7 forecasting models and choosing the best per SKU... "
                    "(first run takes ~15-30 s, then it's cached)"):
        return _forecast(hist, asdict(cfg))


@st.cache_data(show_spinner=False, max_entries=10)
def _policy(_fc, fc_key: tuple, products: pd.DataFrame, pol_dict: dict):
    pol_dict = dict(pol_dict)
    pol_dict["abc_cutoffs"] = tuple(pol_dict["abc_cutoffs"])
    pol_dict["xyz_cutoffs"] = tuple(pol_dict["xyz_cutoffs"])
    return compute_policy(_fc, products, PolicySettings(**pol_dict))


def get_policy():
    fc = get_forecast()
    key = (st.session_state.get("dataset_name"), str(asdict(fc_config())),
           len(st.session_state["sales"]), float(st.session_state["sales"]["quantity"].sum()))
    return fc, _policy(fc, key, st.session_state["products"], asdict(policy_settings()))


@st.cache_data(show_spinner=False, max_entries=4)
def get_daily(sales: pd.DataFrame):
    return daily_matrix(sales) if is_daily_granular(sales) else None


def period_days() -> float:
    return DAYS_PER_PERIOD[fc_config().freq]


def df_download(df: pd.DataFrame, label: str, filename: str, index: bool = True):
    st.download_button(label, df.to_csv(index=index).encode("utf-8"), file_name=filename, mime="text/csv")
