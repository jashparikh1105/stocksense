import numpy as np
import plotly.graph_objects as go
import streamlit as st

from stocksense import ui
from stocksense.optimizer import OptimizerSettings, optimise_orders

ui.setup_page()
st.title("🧮 Budget optimizer")
st.caption("Can't afford every recommended order, or short on space? Find the purchase plan that protects "
           "the most margin, solved as a mixed-integer linear program.")
ui.require_data()

fc, pol = ui.get_policy()
ps = ui.policy_settings()
need = pol[(pol["order_qty"] > 0) | (pol["status"] == "Reorder soon")]
full_cost = float((need["order_qty"].where(need["order_qty"] > 0, need["order_qty_lot"]) * need["unit_cost"]).sum())
if full_cost <= 0:
    st.success("No items need ordering right now, so there is nothing to optimize.")
    st.stop()

used_space = float((pol["unit_volume"] * (pol["on_hand"] + pol["on_order"])).sum())
st.info(f"Recommended orders (reorder now + soon) would cost **{ui.money(full_cost)}** across "
        f"**{len(need)} items**. Current stock occupies **{used_space:,.0f}** space units.")

with st.form("opt_form"):
    c1, c2 = st.columns(2)
    budget = c1.number_input(f"Purchase budget ({ui.cur().strip() or 'currency'})", min_value=0.0,
                             value=float(round(full_cost * 0.6, -3)), step=10000.0,
                             help="Default is 60% of the full requirement, to show how the optimizer prioritises.")
    use_space = c2.checkbox("Limit warehouse space", value=False)
    cap = c2.number_input("Total storage capacity (same unit as 'space per unit')", min_value=0.0,
                          value=float(round(used_space * 1.3 + 1)), step=10.0, disabled=not use_space)
    with st.expander("Advanced"):
        a1, a2, a3, a4 = st.columns(4)
        gw = a1.slider("Goodwill penalty (% of price)", 0, 50, 10, help="Extra cost of a stock-out beyond lost "
                       "margin: customer goes elsewhere, may not return.") / 100
        wa = a2.number_input("Priority weight A", 0.5, 3.0, 1.3, 0.1)
        wb = a3.number_input("Priority weight B", 0.5, 3.0, 1.0, 0.1)
        wc = a4.number_input("Priority weight C", 0.1, 3.0, 0.8, 0.1)
        include_soon = st.checkbox("Include 'Reorder soon' items", value=True)
    go_ = st.form_submit_button("🚀 Optimize purchase plan", type="primary")

if go_:
    s = OptimizerSettings(budget=budget, storage_capacity=cap if use_space else None, goodwill_share=gw,
                          class_weights={"A": wa, "B": wb, "C": wc}, holding_rate=ps.holding_rate,
                          order_cost=ps.order_cost, include_soon=include_soon)
    with st.spinner("Solving mixed-integer program..."):
        st.session_state["opt_result"] = optimise_orders(pol, s)
        st.session_state["opt_settings"] = s

res = st.session_state.get("opt_result")
if res is None:
    st.stop()

if res.status.startswith("INFEASIBLE"):
    st.error("No feasible plan. Check budget and capacity.")
    st.stop()

m = res.metrics
st.subheader(f"Result · solver status: {res.status}")
c = st.columns(4)
c[0].metric("Spend", ui.money(res.spend), f"{res.spend / max(st.session_state['opt_settings'].budget, 1):.0%} of budget",
            delta_color="off")
c[1].metric("Margin protected", ui.pct(m["value_coverage"]),
            f"{(m['value_coverage'] - m['baseline_value_coverage']) * 100:+.1f} pts vs rule of thumb",
            help="Share of the at-risk margin (penalty-weighted demand) that this plan covers.")
c[2].metric("Expected cost avoided vs rule of thumb", ui.money(m["improvement"]),
            f"{m['improvement_pct']:.1%} lower cost", help="Difference in objective (stock-out penalty + "
            "overstock + ordering cost) between the optimal plan and 'fund the biggest sellers first'.")
c[3].metric("Order lines", m["lines"], f"{m['lines'] - m['baseline_lines']:+d} vs rule of thumb", delta_color="off")

left, right = st.columns([1, 1])
with left:
    fig = go.Figure()
    cats = ["Margin protected", "Units of target covered"]
    base_units = float(np.minimum(res.plan["rule_of_thumb_qty"], res.plan["target"]).sum() / max(m["target_units"], 1))
    fig.add_bar(name="Rule of thumb (biggest sellers first)", x=cats,
                y=[m["baseline_value_coverage"] * 100, base_units * 100],
                marker=dict(color=ui.SERIES[0], cornerradius=4))
    fig.add_bar(name="StockSense optimal", x=cats, y=[m["value_coverage"] * 100, m["target_coverage"] * 100],
                marker=dict(color=ui.SERIES[1], cornerradius=4))
    fig.update_layout(barmode="group", height=360, yaxis_title="% of target", yaxis_range=[0, 105],
                      title="Same budget, better allocation", bargroupgap=0.08)
    st.plotly_chart(fig, width="stretch")
with right:
    by_cls = res.plan.assign(v=res.plan["optimised_value"]).groupby("abc")["v"].sum().reindex(["A", "B", "C"]).fillna(0)
    base_cls = (res.plan.assign(v=res.plan["rule_of_thumb_qty"] * res.plan["unit_cost"])
                .groupby("abc")["v"].sum().reindex(["A", "B", "C"]).fillna(0))
    fig = go.Figure()
    fig.add_bar(name="Rule of thumb", x=["Class A", "Class B", "Class C"], y=base_cls.values,
                marker=dict(color=ui.SERIES[0], cornerradius=4))
    fig.add_bar(name="StockSense optimal", x=["Class A", "Class B", "Class C"], y=by_cls.values,
                marker=dict(color=ui.SERIES[1], cornerradius=4))
    fig.update_layout(barmode="group", height=360, title="Where the money goes", yaxis_title=f"Spend ({ui.cur().strip()})",
                      bargroupgap=0.08)
    st.plotly_chart(fig, width="stretch")

st.caption("Why the allocation differs: the optimizer funds the items that protect the most margin **per rupee "
           "spent**, so a high-margin item can beat a bigger-selling, low-margin one. Instinct usually funds the "
           "biggest sellers first.")
st.markdown("#### Optimal purchase plan")
show = res.plan[["name", "supplier", "abc", "target", "optimised_qty", "rule_of_thumb_qty", "unit_cost",
                 "optimised_value", "coverage", "margin_at_risk"]]
st.dataframe(show, width="stretch", height=460, column_config={
    "name": "Item", "supplier": "Supplier", "abc": "ABC",
    "target": st.column_config.NumberColumn("Policy target", format="%.0f"),
    "optimised_qty": st.column_config.NumberColumn("Optimal qty", format="%.0f"),
    "rule_of_thumb_qty": st.column_config.NumberColumn("Rule-of-thumb qty", format="%.0f"),
    "unit_cost": st.column_config.NumberColumn("Unit cost", format="%.2f"),
    "optimised_value": st.column_config.NumberColumn("Spend", format="%.0f"),
    "coverage": st.column_config.ProgressColumn("Target covered", format="percent", min_value=0, max_value=1),
    "margin_at_risk": st.column_config.NumberColumn("Margin still at risk", format="%.0f"),
})
c1, c2 = st.columns(2)
with c1:
    ui.df_download(res.plan, "Download plan (CSV)", "stocksense_optimal_plan.csv")
c2.page_link("views/orders.py", label="Turn this plan into purchase orders →", icon="🧾")

with st.expander("📐 The optimization model"):
    st.markdown(r"""
For each item $i$ with policy target $T_i$, choose integer packs $n_i$ (order $q_i = \text{pack}_i \cdot n_i$):

$$\min \sum_i p_i\,u_i \;+\; \sum_i h_i\,o_i \;+\; \sum_i S\,y_i$$

subject to $u_i \ge T_i - q_i$, $o_i \ge q_i - T_i$ (shortfall / excess vs target),
$\sum_i c_i q_i \le B$ (budget), $\sum_i v_i q_i \le V_{free}$ (space),
$\text{MOQ}_i\,y_i \le q_i \le U_i\,y_i$ with $y_i \in \{0,1\}$.

$p_i$ = (unit margin + goodwill × price) × class weight, $h_i$ = holding cost of carrying an excess unit for 3 months,
$S$ = fixed cost per order line. Solved to optimality with CBC (via Google OR-Tools).

**Rule of thumb** baseline: fund full targets for the biggest sellers by sales value until budget or space run out,
which is how most owners prioritise by instinct.
""")
