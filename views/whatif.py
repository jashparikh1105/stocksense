import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from stocksense import ui
from stocksense.simulation import Scenario, inputs_from_policy, portfolio_simulation, simulate, stress_test_rop

ui.setup_page()
st.title("🌪️ What-if simulator")
st.caption("Stress-test your inventory policy with Monte Carlo simulation: 1,000 possible futures, day by day.")
ui.require_data()

fc, pol = ui.get_policy()
ps = ui.policy_settings()
daily = ui.get_daily(st.session_state["sales"])
sigma = fc.best["rmse"]
pdays = ui.period_days()

PRESETS = {
    "Custom": None,
    "Supplier delay: +14 days for 2 months": dict(delay_days=14, delay_start=0, delay_duration=60),
    "Demand spike: +50% for 1 month": dict(spike_multiplier=1.5, spike_start=14, spike_duration=30),
    "Perfect storm: delay + spike": dict(delay_days=14, delay_start=0, delay_duration=60,
                                         spike_multiplier=1.5, spike_start=14, spike_duration=30),
    "Unreliable supplier: lead-time variability x3": dict(lt_std_multiplier=3.0),
}

with st.container(border=True):
    st.markdown("**Build a scenario**")
    preset = st.selectbox("Start from a preset", list(PRESETS), index=1)
    p = PRESETS[preset] or {}
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("🚚 **Supplier delay**")
        delay = st.slider("Extra lead-time days", 0, 60, int(p.get("delay_days", 0)))
        d_start = st.slider("Delay starts on day", 0, 150, int(p.get("delay_start", 0)))
        d_dur = st.slider("Delay lasts (days)", 0, 180, int(p.get("delay_duration", 0)))
    with c2:
        st.markdown("📈 **Demand spike**")
        spike = st.slider("Demand multiplier", 0.3, 3.0, float(p.get("spike_multiplier", 1.0)), 0.05,
                          help="1.5 = 50% more demand; 0.7 = a 30% slump")
        s_start = st.slider("Spike starts on day", 0, 150, int(p.get("spike_start", 0)))
        s_dur = st.slider("Spike lasts (days)", 0, 180, int(p.get("spike_duration", 0)))
    with c3:
        st.markdown("🎲 **Simulation**")
        lt_mult = st.slider("Lead-time variability multiplier", 0.5, 4.0, float(p.get("lt_std_multiplier", 1.0)), 0.25)
        horizon = st.slider("Horizon (days)", 60, 365, 180, 30)
        n_sims = st.select_slider("Simulated futures", [200, 500, 1000, 2000], 1000)

scen = Scenario(name=preset, delay_days=delay, delay_start=d_start, delay_duration=d_dur,
                spike_multiplier=spike, spike_start=s_start, spike_duration=s_dur, lt_std_multiplier=lt_mult)

tab_item, tab_port = st.tabs(["Single item deep-dive", "Whole portfolio impact"])

with tab_item:
    names = pol["name"].to_dict()
    active = pol[pol["annual_demand"] > 0].sort_values("annual_demand", ascending=False)
    sku = st.selectbox("Item", active.index, format_func=lambda s: f"{s} · {names[s]}")
    r = pol.loc[sku]
    inp = inputs_from_policy(r, daily[sku].values if daily is not None else None, ps.holding_rate,
                             ps.order_cost, sigma.get(sku), pdays)
    base = simulate(inp, Scenario(), horizon, n_sims)
    sc = simulate(inp, scen, horizon, n_sims)

    c = st.columns(4)
    c[0].metric("Fill rate", ui.pct(sc.fill_rate), f"{(sc.fill_rate - base.fill_rate) * 100:+.1f} pts vs baseline",
                help="Share of customer demand served from stock.")
    c[1].metric(f"P(stock-out) in {horizon} days", ui.pct(sc.stockout_prob, 0),
                f"{(sc.stockout_prob - base.stockout_prob) * 100:+.0f} pts", delta_color="inverse")
    c[2].metric("Expected lost revenue", ui.money(sc.lost_revenue),
                f"{ui.money(sc.lost_revenue - base.lost_revenue)} vs baseline", delta_color="inverse")
    c[3].metric("Avg stock-out days", f"{sc.avg_stockout_days:.1f}",
                f"{sc.avg_stockout_days - base.avg_stockout_days:+.1f}", delta_color="inverse")

    x = np.arange(horizon)
    fig = go.Figure()
    for res, name, color, rgba in [(base, "Baseline", ui.SERIES[0], "rgba(37,125,224,0.15)"),
                                   (sc, "Scenario", ui.SERIES[1], "rgba(244,114,48,0.18)")]:
        pc = res.percentiles
        fig.add_scatter(x=list(x) + list(x[::-1]), y=list(pc["p90"]) + list(pc["p10"][::-1]), fill="toself",
                        fillcolor=rgba, line=dict(width=0), name=f"{name}: 10-90% range", hoverinfo="skip")
        fig.add_scatter(x=x, y=pc["p50"], name=f"{name}: median", line=dict(color=color, width=2),
                        hovertemplate="Day %{x}: %{y:,.0f} units<extra>" + name + "</extra>")
    fig.add_hline(y=r["reorder_point"], line=dict(color="#666", dash="dash", width=1),
                  annotation_text="Reorder point", annotation_position="top right")
    for start, dur, label in [(d_start, d_dur if delay else 0, "delay window"), (s_start, s_dur if spike != 1 else 0, "spike window")]:
        if dur:
            fig.add_vrect(x0=start, x1=min(start + dur, horizon), fillcolor="#efefef", opacity=0.45, line_width=0,
                          annotation_text=label, annotation_position="top left")
    fig.update_layout(height=420, hovermode="x unified", xaxis_title="Days from today", yaxis_title="Units on hand",
                      title=f"Simulated stock on hand · {n_sims:,} futures", legend=dict(y=-0.25))
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns([1, 1])
    with c1:
        fig = go.Figure()
        fig.add_histogram(x=base.fill_rate_dist * 100, name="Baseline", opacity=0.75, nbinsx=30,
                          marker=dict(color=ui.SERIES[0]))
        fig.add_histogram(x=sc.fill_rate_dist * 100, name="Scenario", opacity=0.75, nbinsx=30,
                          marker=dict(color=ui.SERIES[1]))
        fig.update_layout(barmode="overlay", height=320, xaxis_title="Fill rate per simulated future (%)",
                          yaxis_title="Futures", title="Distribution of outcomes",
                          legend=dict(y=-0.32))
        st.plotly_chart(fig, width="stretch")
    with c2:
        cmp = pd.DataFrame({"Baseline": base.as_dict(), "Scenario": sc.as_dict()})
        cmp = cmp.loc[["fill_rate", "stockout_prob", "lost_units", "lost_revenue", "avg_on_hand",
                       "orders_placed", "holding_cost", "ordering_cost", "total_cost"]]
        cmp.index = ["Fill rate", "P(any stock-out)", "Lost units", "Lost revenue", "Avg units on hand",
                     "Orders placed", "Holding cost", "Ordering cost", "Total cost incl. lost margin"]
        st.dataframe(cmp.style.format("{:,.3f}", subset=pd.IndexSlice[["Fill rate", "P(any stock-out)"], :])
                     .format("{:,.0f}", subset=pd.IndexSlice[cmp.index[2:], :]), width="stretch")

    st.markdown("#### 🛡️ Stress-tested reorder point")
    target = st.slider("Target fill rate under this scenario", 0.80, 0.995, 0.97, 0.005, format="%.3f")
    if st.button("Find the reorder point that survives this scenario"):
        with st.spinner("Searching (bisection over simulated reorder points)..."):
            rop, best = stress_test_rop(inp, scen, target, horizon, n_sims=min(n_sims, 500))
        extra = rop - r["reorder_point"]
        c = st.columns(3)
        c[0].metric("Current reorder point", f"{r['reorder_point']:,.0f}")
        c[1].metric("Stress-tested reorder point", f"{rop:,.0f}", f"{extra:+,.0f} units")
        c[2].metric("Extra capital tied up", ui.money(max(extra, 0) * r["unit_cost"]))
        st.caption(f"With a reorder point of {rop:,.0f}, simulated fill rate under this scenario is "
                   f"{best.fill_rate:.1%}. Use it as a temporary buffer while the risk lasts, then revert.")

with tab_port:
    st.write("Runs baseline and scenario for every active item (300 futures each) and ranks where the "
             "scenario hurts most.")
    if st.button("▶️ Run portfolio simulation", type="primary"):
        with st.spinner("Simulating every item..."):
            st.session_state["port_sim"] = (portfolio_simulation(pol, daily, scen, ps.holding_rate, ps.order_cost,
                                                                 horizon, 300, sigma=sigma, period_days=pdays), preset)
    if "port_sim" in st.session_state:
        ptab, label = st.session_state["port_sim"]
        st.caption(f"Scenario: {label}")
        rev_total = (pol["annual_demand"] * pol["unit_price"]).sum() * horizon / 365
        c = st.columns(3)
        wb = np.average(ptab["base_fill"], weights=pol.loc[ptab.index, "annual_demand"] * pol.loc[ptab.index, "unit_price"])
        ws = np.average(ptab["scen_fill"], weights=pol.loc[ptab.index, "annual_demand"] * pol.loc[ptab.index, "unit_price"])
        c[0].metric("Revenue-weighted fill rate", ui.pct(ws), f"{(ws - wb) * 100:+.1f} pts")
        c[1].metric("Extra lost revenue", ui.money(ptab["extra_lost_rev"].sum()),
                    f"{ptab['extra_lost_rev'].sum() / max(rev_total, 1):.1%} of period revenue", delta_color="off")
        c[2].metric("Items losing > 5 pts fill rate", int((ptab["fill_drop"] > 0.05).sum()))
        worst = ptab.sort_values("extra_lost_rev", ascending=False).head(15)
        fig = go.Figure(go.Bar(x=worst["extra_lost_rev"], y=[f"{s} · {n[:28]}" for s, n in zip(worst.index, worst["name"])],
                               orientation="h", marker=dict(color=ui.SERIES[1], cornerradius=4),
                               hovertemplate="%{y}<br>Extra lost revenue: %{x:,.0f}<extra></extra>"))
        fig.update_layout(height=480, yaxis=dict(autorange="reversed"), title="Most exposed items",
                          xaxis_title=f"Extra lost revenue ({ui.cur().strip()})")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(ptab.sort_values("extra_lost_rev", ascending=False).style.format({
            "base_fill": "{:.1%}", "scen_fill": "{:.1%}", "base_stockout_prob": "{:.0%}", "scen_stockout_prob": "{:.0%}",
            "base_lost_rev": "{:,.0f}", "scen_lost_rev": "{:,.0f}", "base_cost": "{:,.0f}", "scen_cost": "{:,.0f}",
            "fill_drop": "{:+.1%}", "extra_lost_rev": "{:,.0f}"}), width="stretch", height=400)
