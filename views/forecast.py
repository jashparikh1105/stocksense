import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from stocksense import ui
from stocksense.forecasting import ALL_MODELS, MODEL_LABELS, ForecastConfig

ui.setup_page()
st.title("📈 Demand forecast")
ui.require_data()

cfg = ui.fc_config()
with st.expander("⚙️ Forecast settings", expanded=False):
    with st.form("fc_form"):
        c1, c2, c3 = st.columns(3)
        freq = c1.radio("Granularity", ["W", "M"], index=["W", "M"].index(cfg.freq),
                        format_func={"W": "Weekly", "M": "Monthly"}.get, horizontal=True)
        horizon = c2.slider("Forecast horizon (periods)", 4, 26, cfg.horizon)
        test = c3.slider("Back-test window (periods)", 4, 26, cfg.test_periods,
                         help="How many recent periods are held out to measure accuracy.")
        models = st.multiselect("Models to compete", ALL_MODELS, default=cfg.models,
                                format_func=MODEL_LABELS.get)
        margin = st.slider("Switch margin", 0.0, 0.3, cfg.switch_margin, 0.05,
                           help="An item only gets its own specialist model if it beats the portfolio-best "
                                "model by this much. Higher = more robust, less noise-chasing.")
        if st.form_submit_button("Run forecast", type="primary"):
            st.session_state["fc_cfg"] = dict(freq=freq, horizon=horizon, test_periods=test,
                                              models=models or list(ALL_MODELS), switch_margin=margin)
            st.session_state.pop("opt_result", None)
            st.rerun()

fc = ui.get_forecast()
lb = fc.leaderboard()
unit = "week" if fc.config.freq == "W" else "month"
naive = lb.loc[lb["key"] == "seasonal_naive", "wape"]
auto = lb.loc[lb["key"] == "auto", "wape"].iloc[0]

c = st.columns(5)
c[0].metric(f"{fc.config.test_periods}-{unit} accuracy", ui.pct(fc.window_accuracy()),
            help="1 - WAPE of each item's total demand over the hold-out window. This is what drives ordering, "
                 "because one purchase order covers several periods of demand. Out-of-sample.")
c[4].metric(f"Per-{unit} accuracy", ui.pct(max(0, 1 - auto)),
            help="Period-by-period accuracy. Naturally low for lumpy B2B items, since timing of single orders "
                 "is unpredictable. Out-of-sample: models chosen on an earlier window, scored on the latest.")
if len(naive):
    c[1].metric("Error reduction vs naive", ui.pct((naive.iloc[0] - auto) / naive.iloc[0]),
                help="Compared with 'same as last year', the usual rule of thumb.")
c[2].metric("Forecast bias", ui.pct(lb.loc[lb["key"] == "auto", "bias"].iloc[0]),
            help="Positive = over-forecasting. Close to 0 is ideal.")
c[3].metric("Intermittent items", int(fc.best["intermittent"].sum()),
            help="Items with no sales in more than 30% of periods.")

tab_item, tab_lb, tab_table = st.tabs(["Item forecast", "Model leaderboard", "All items"])

with tab_item:
    names = st.session_state["products"].set_index("sku")["name"].to_dict()
    order = fc.history.sum().sort_values(ascending=False).index
    sku = st.selectbox("Item", order, format_func=lambda s: f"{s} · {names.get(s, '')}")
    b = fc.best.loc[sku]
    h = fc.history[sku]
    fig = go.Figure()
    fig.add_scatter(x=h.index, y=h.values, name="Actual", line=dict(color=ui.SERIES[0], width=2),
                    hovertemplate="%{x|%d %b %Y}: %{y:,.0f}<extra>Actual</extra>")
    bt = fc.backtest[b["model"]][sku]
    fig.add_scatter(x=bt.index, y=bt.values, name="Back-test (hold-out)",
                    line=dict(color=ui.SERIES[2], width=2, dash="dot"),
                    hovertemplate="%{x|%d %b %Y}: %{y:,.1f}<extra>Back-test</extra>")
    f, lo, hi = fc.forecast[sku], fc.lower[sku], fc.upper[sku]
    fig.add_scatter(x=list(f.index) + list(f.index[::-1]), y=list(hi.values) + list(lo.values[::-1]),
                    fill="toself", fillcolor="rgba(244,114,48,0.15)", line=dict(width=0),
                    name="80% interval", hoverinfo="skip")
    fig.add_scatter(x=f.index, y=f.values, name="Forecast", line=dict(color=ui.SERIES[1], width=2),
                    hovertemplate="%{x|%d %b %Y}: %{y:,.1f}<extra>Forecast</extra>")
    fig.add_vrect(x0=bt.index[0], x1=bt.index[-1], fillcolor="#efefef", opacity=0.5, line_width=0,
                  annotation_text="hold-out", annotation_position="top left")
    fig.update_layout(height=430, hovermode="x unified", yaxis_title=f"Units per {unit}",
                      title=f"{sku} · chosen model: {MODEL_LABELS[b['model']]}")
    st.plotly_chart(fig, width="stretch")
    c = st.columns(5)
    c[0].metric("Model", MODEL_LABELS[b["model"]].split(" (")[0])
    c[1].metric("WAPE (hold-out)", ui.pct(b["wape"]) if np.isfinite(b["wape"]) else "n/a")
    c[2].metric("MASE", f"{b['mase']:.2f}" if np.isfinite(b["mase"]) else "n/a",
                help="< 1 means better than a naive one-step forecast.")
    c[3].metric(f"Next {fc.config.horizon} {unit}s", f"{f.sum():,.0f} units")
    c[4].metric("Zero-sale periods", ui.pct(b["zero_share"], 0))
    if b["intermittent"]:
        st.info("This item sells intermittently (lumpy B2B orders). Period-level error looks high for such items; "
                "what matters for stocking is total demand over the lead time, which the policy page handles.")

    with st.expander("Compare every model on this item"):
        m = fc.metrics[fc.metrics["sku"] == sku].copy()
        m["model"] = m["model"].map(MODEL_LABELS)
        st.dataframe(m.drop(columns="sku").set_index("model").sort_values("wape").style.format(
            {"wape": "{:.1%}", "mase": "{:.2f}", "bias": "{:+.1%}", "rmse": "{:.2f}"}), width="stretch")
        fig2 = go.Figure()
        fig2.add_scatter(x=fc.test_actual.index, y=fc.test_actual[sku], name="Actual",
                         line=dict(color="#191919", width=2))
        for i, (mk, pred) in enumerate(fc.backtest.items()):
            fig2.add_scatter(x=pred.index, y=pred[sku], name=MODEL_LABELS[mk],
                             line=dict(width=1.5, color=ui.SERIES[i % 8]))
        fig2.update_layout(height=360, hovermode="x unified", title="Hold-out predictions by model",
                           yaxis_title=f"Units per {unit}")
        st.plotly_chart(fig2, width="stretch")

with tab_lb:
    st.markdown(f"Portfolio accuracy on the latest **{fc.config.test_periods}-{unit} hold-out** "
                f"({fc.config.n_folds} rolling-origin folds). Lower WAPE is better.")
    show = lb.copy()
    fig = go.Figure(go.Bar(
        x=show["wape"] * 100, y=show["model"], orientation="h",
        marker=dict(color=[ui.SERIES[1] if k == "auto" else ui.SERIES[0] for k in show["key"]], cornerradius=4),
        text=[f"{v:.1%}" for v in show["wape"]], textposition="outside",
        hovertemplate="%{y}: WAPE %{x:.1f}%<extra></extra>"))
    fig.update_layout(height=380, xaxis_title="WAPE (%)", yaxis=dict(autorange="reversed"),
                      title="Weighted absolute percentage error by model")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(show.drop(columns="key").set_index("model").rename(columns={
        "wape": f"WAPE per {unit}", "window_wape": f"WAPE on {fc.config.test_periods}-{unit} total",
        "bias": "Bias", "skus_won": "Items won"}).style.format(
        {f"WAPE per {unit}": "{:.1%}", f"WAPE on {fc.config.test_periods}-{unit} total": "{:.1%}", "Bias": "{:+.1%}"}),
        width="stretch")
    st.caption("**Auto-select** is the model mix StockSense actually uses. Its score is out-of-sample: each "
               "item's model was chosen on the earlier fold, then scored on the latest one. "
               "'Items won' counts final model choices.")

with tab_table:
    t = fc.best.copy()
    t["model"] = t["model"].map(MODEL_LABELS)
    t["name"] = t.index.map(names)
    t[f"forecast_next_{fc.config.horizon}"] = fc.forecast.sum()
    t = t[["name", "model", "wape", "mase", "bias", "zero_share", f"forecast_next_{fc.config.horizon}"]]
    st.dataframe(t.style.format({"wape": "{:.1%}", "mase": "{:.2f}", "bias": "{:+.1%}", "zero_share": "{:.0%}",
                                 f"forecast_next_{fc.config.horizon}": "{:,.0f}"}),
                 width="stretch", height=520)
    out = fc.forecast.T.copy()
    out.columns = [d.strftime("%Y-%m-%d") for d in out.columns]
    ui.df_download(out, "Download forecast (CSV)", "stocksense_forecast.csv")
