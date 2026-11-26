from dataclasses import asdict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from stocksense import ui
from stocksense.forecasting import MODEL_LABELS
from stocksense.inventory import policy_summary

ui.setup_page()
st.title("📦 Inventory policy")
st.caption("Safety stock, reorder point and order quantity for every item, from your forecast and service targets.")
ui.require_data()

ps = ui.policy_settings()
with st.expander("⚙️ Policy settings: service levels and costs", expanded=False):
    with st.form("pol_form"):
        st.markdown("**Target cycle service level by ABC class**: the chance of *not* running out "
                    "during a replenishment cycle. A = top ~80% of sales value.")
        c = st.columns(3)
        sa = c[0].slider("Class A", 0.80, 0.995, ps.service_levels["A"], 0.005, format="%.3f")
        sb = c[1].slider("Class B", 0.80, 0.995, ps.service_levels["B"], 0.005, format="%.3f")
        sc = c[2].slider("Class C", 0.70, 0.99, ps.service_levels["C"], 0.01, format="%.2f")
        c = st.columns(4)
        hr = c[0].number_input("Holding cost (% of unit cost per year)", 5.0, 60.0, ps.holding_rate * 100, 1.0,
                               help="Interest on capital + storage + insurance + obsolescence. 20-30% is typical.")
        oc = c[1].number_input(f"Cost per order line ({ui.cur().strip() or 'currency'})", 0.0, 100000.0,
                               ps.order_cost, 50.0, help="Admin, transport and receiving cost per order placed.")
        rp = c[2].number_input("Review period (days)", 0.0, 60.0, ps.review_period_days, 1.0,
                               help="0 = you can order any day. 7 = you only place orders weekly.")
        ov = c[3].number_input("Overstock threshold (days of cover)", 30.0, 720.0, ps.overstock_cover_days, 10.0)
        if st.form_submit_button("Apply", type="primary"):
            new = asdict(ps)
            new.update(service_levels={"A": sa, "B": sb, "C": sc}, holding_rate=hr / 100, order_cost=oc,
                       review_period_days=rp, overstock_cover_days=ov)
            st.session_state["policy_cfg"] = new
            st.session_state.pop("opt_result", None)
            st.rerun()

fc, pol = ui.get_policy()
k = policy_summary(pol)
c = st.columns(5)
c[0].metric("🔴 Reorder now", k["reorder_now"])
c[1].metric("Suggested order value", ui.money(k["order_value"]))
c[2].metric("Safety stock value", ui.money(k["safety_stock_value"]),
            help="Capital held as buffer against forecast error and lead-time variability.")
c[3].metric("Excess stock value", ui.money(k["excess_value"]))
c[4].metric("Annual holding + ordering cost", ui.money(k["annual_cost"]))

tab_tbl, tab_item, tab_seg = st.tabs(["Policy table", "Explain one item", "ABC-XYZ segments"])

with tab_tbl:
    f1, f2, f3 = st.columns(3)
    stat = f1.multiselect("Status", list(ui.STATUS), default=[s for s in ui.STATUS if s != "No demand"])
    cls = f2.multiselect("ABC class", ["A", "B", "C"], default=["A", "B", "C"])
    sup = f3.multiselect("Supplier", sorted(pol["supplier"].unique()))
    view = pol[pol["status"].isin(stat) & pol["abc"].isin(cls)]
    if sup:
        view = view[view["supplier"].isin(sup)]
    show = view[["name", "abc", "xyz", "status", "daily_demand", "lead_time_days", "safety_stock",
                 "reorder_point", "order_qty_lot", "on_hand", "on_order", "order_qty", "order_value",
                 "days_of_cover", "service_level"]].copy()
    rank = {k: i for i, k in enumerate(ui.STATUS)}
    show = show.assign(_r=show["status"].map(rank)).sort_values(["_r", "order_value"], ascending=[True, False]).drop(columns="_r")
    show["status"] = show["status"].map(ui.status_label)
    show.index.name = "SKU"
    st.dataframe(show, width="stretch", height=520, column_config={
        "name": "Item", "abc": "ABC", "xyz": "XYZ", "status": "Status",
        "daily_demand": st.column_config.NumberColumn("Demand/day", format="%.2f"),
        "lead_time_days": st.column_config.NumberColumn("Lead time (d)", format="%.0f"),
        "safety_stock": st.column_config.NumberColumn("Safety stock", format="%.0f"),
        "reorder_point": st.column_config.NumberColumn("Reorder point", format="%.0f"),
        "order_qty_lot": st.column_config.NumberColumn("EOQ (packs)", format="%.0f",
                                                       help="Economic order quantity rounded up to pack size and MOQ."),
        "on_hand": st.column_config.NumberColumn("On hand", format="%.0f"),
        "on_order": st.column_config.NumberColumn("On order", format="%.0f"),
        "order_qty": st.column_config.NumberColumn("Order now", format="%.0f"),
        "order_value": st.column_config.NumberColumn("Order value", format="%.0f"),
        "days_of_cover": st.column_config.NumberColumn("Days of cover", format="%.0f"),
        "service_level": st.column_config.NumberColumn("Service target", format="%.3f"),
    })
    ui.df_download(pol, "Download full policy (CSV)", "stocksense_policy.csv")

with tab_item:
    names = pol["name"].to_dict()
    sku = st.selectbox("Item", pol.sort_values("order_value", ascending=False).index,
                       format_func=lambda s: f"{s} · {names[s]}", key="pol_item")
    r = pol.loc[sku]
    st.markdown(f"#### {ui.status_label(r['status'])} · {r['name']}")
    c = st.columns(4)
    c[0].metric("Reorder point", f"{r['reorder_point']:,.0f}")
    c[1].metric("Safety stock", f"{r['safety_stock']:,.0f}")
    c[2].metric("Order quantity (EOQ)", f"{r['order_qty_lot']:,.0f}", help=f"Raw EOQ {r['eoq']:,.1f}, "
                f"rounded to pack {r['pack_size']:.0f} / MOQ {r['moq']:.0f}")
    c[3].metric("Order now", f"{r['order_qty']:,.0f}", help="Order-up-to (ROP + EOQ) minus inventory position.")

    # Deterministic projection of on-hand under the policy (forecast demand, mean lead time)
    days = 150
    rate = np.repeat(fc.forecast[sku].values / ui.period_days(), int(np.ceil(ui.period_days())))[:days]
    if len(rate) < days:
        rate = np.concatenate([rate, np.repeat(rate[-1] if len(rate) else 0, days - len(rate))])
    oh, pipe = r["on_hand"], {}
    if r["on_order"] > 0:
        pipe[int(max(1, r["lead_time_days"] // 2))] = r["on_order"]
    proj, orders = [], []
    for t in range(days):
        oh += pipe.pop(t, 0)
        oh = max(oh - rate[t], 0)
        ip = oh + sum(pipe.values())
        if ip <= r["reorder_point"] and r["annual_demand"] > 0:
            q = max(r["order_qty_lot"], r["reorder_point"] - ip + r["order_qty_lot"])
            q = np.ceil(q / max(r["pack_size"], 1)) * max(r["pack_size"], 1)
            arr = t + int(round(r["lead_time_days"]))
            pipe[arr] = pipe.get(arr, 0) + q
            orders.append(t)
        proj.append(oh)
    x = pd.date_range(fc.history.index[-1] + pd.Timedelta(days=7), periods=days, freq="D")
    fig = go.Figure()
    fig.add_scatter(x=x, y=proj, name="Projected on-hand", line=dict(color=ui.SERIES[0], width=2),
                    hovertemplate="%{x|%d %b}: %{y:,.0f} units<extra></extra>")
    fig.add_hline(y=r["reorder_point"], line=dict(color=ui.SERIES[1], dash="dash", width=2),
                  annotation_text="Reorder point", annotation_position="top right")
    fig.add_hline(y=r["safety_stock"], line=dict(color=ui.SERIES[7], dash="dot", width=2),
                  annotation_text="Safety stock", annotation_position="bottom right")
    if orders:
        fig.add_scatter(x=x[orders], y=np.array(proj)[orders], mode="markers", name="Order placed",
                        marker=dict(size=10, color=ui.SERIES[1], symbol="triangle-down",
                                    line=dict(color="white", width=2)))
    fig.update_layout(height=380, title="Projected stock if you follow this policy (expected demand)",
                      yaxis_title="Units on hand", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    c = ui.cur()
    st.markdown(f"""
**How these numbers were calculated**

| Step | Value |
|---|---|
| Forecast model | {MODEL_LABELS[r['model']]} |
| Average demand | {r['daily_demand']:.2f} units/day ({r['annual_demand']:,.0f}/year) |
| Lead time | {r['lead_time_days']:.0f} ± {r['lead_time_std_days']:.0f} days (+ {ps.review_period_days:.0f}-day review period) |
| Demand over lead time (seasonality-aware) | {r['lead_time_demand']:,.1f} units |
| Uncertainty over lead time, σ | {r['sigma_ltd']:,.1f} units (forecast error + lead-time variability) |
| Service target (class {r['abc']}) | {r['service_level']:.1%} → z = {r['z']:.2f} |
| **Safety stock** = z × σ | **{r['safety_stock']:,.1f}** |
| **Reorder point** = lead-time demand + safety stock | **{r['reorder_point']:,.1f}** |
| **EOQ** = √(2·D·S / H) | √(2 × {r['annual_demand']:,.0f} × {ps.order_cost:,.0f} / ({ps.holding_rate:.0%} × {c}{r['unit_cost']:,.0f})) = {r['eoq']:,.1f} → **{r['order_qty_lot']:,.0f}** after pack/MOQ |
| Expected fill rate | {r['expected_fill_rate']:.2%} of demand served from stock |
""")

with tab_seg:
    st.markdown("**ABC** ranks items by annual sales value (A = top 80%). **XYZ** ranks demand stability "
                "by coefficient of variation (X steady, Y variable, Z erratic). Each segment deserves a "
                "different strategy.")
    m = pol.groupby(["abc", "xyz"]).size().unstack(fill_value=0).reindex(index=["A", "B", "C"],
                                                                          columns=["X", "Y", "Z"], fill_value=0)
    v = (pol.assign(v=pol["annual_demand"] * pol["unit_price"]).groupby(["abc", "xyz"])["v"].sum()
         .unstack(fill_value=0).reindex(index=["A", "B", "C"], columns=["X", "Y", "Z"], fill_value=0))
    text = [[f"{m.loc[a, x]} item{'s' if m.loc[a, x] != 1 else ''}<br>{ui.money(v.loc[a, x])}/yr" for x in m.columns] for a in m.index]
    fig = go.Figure(go.Heatmap(
        z=v.values, x=["X · steady", "Y · variable", "Z · erratic"], y=["A · high value", "B", "C · low value"],
        text=text, texttemplate="%{text}", colorscale=[[0, "#cce3fd"], [0.5, "#519ced"], [1, "#0e3d7e"]],
        showscale=False, xgap=2, ygap=2, hovertemplate="%{y} / %{x}<br>%{text}<extra></extra>"))
    fig.update_layout(height=360, title="Annual sales value by segment", yaxis=dict(autorange="reversed"))
    st.plotly_chart(fig, width="stretch")
    st.markdown("""
| Segment | Suggested strategy |
|---|---|
| **AX, BX** | Lean: tight safety stock, frequent small orders, negotiate reliable lead times |
| **AY, AZ** | Protect: high service target, watch closely, consider supplier agreements |
| **CX, CY** | Automate: simple reorder rules, larger less frequent orders |
| **CZ** | Question: make-to-order, drop-ship, or delist slow erratic items |
""")
