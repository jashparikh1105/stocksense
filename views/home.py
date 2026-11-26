import plotly.graph_objects as go
import streamlit as st

from stocksense import ui
from stocksense.inventory import policy_summary
from stocksense.synth import PROFILES

ui.setup_page()

st.markdown(
    """<div class="ss-hero">
    <h1>📦 StockSense</h1>
    <p>Inventory and procurement optimizer for small businesses. It forecasts demand from your sales
    history, tells you <b>what to reorder, when and how much</b>, finds the best purchase plan within
    your budget and storage space, and stress-tests it against supplier delays and demand spikes.</p>
    <span class="ss-pill">Forecasting</span><span class="ss-pill">Inventory theory</span>
    <span class="ss-pill">Mixed-integer optimization</span><span class="ss-pill">Monte Carlo simulation</span>
    </div>""",
    unsafe_allow_html=True,
)
st.write("")

if not ui.has_data():
    st.subheader("Get started in 10 seconds")
    c1, c2 = st.columns([1.2, 1])
    with c1:
        with st.container(border=True):
            st.markdown("#### ⚡ Try a demo business")
            prof = st.radio("Pick a sample business", list(PROFILES), format_func=lambda k: PROFILES[k],
                            label_visibility="collapsed")
            if st.button("Load demo data", type="primary", width="stretch"):
                ui.load_demo(prof)
                st.rerun()
            st.caption("3 years of realistic simulated sales with stock levels, costs, lead times and suppliers.")
    with c2:
        with st.container(border=True):
            st.markdown("#### 📥 Use your own data")
            st.write("Upload a CSV or Excel export from Tally, Zoho, Shopify, or any spreadsheet. "
                     "All you need is **date, item and quantity** per sale.")
            st.page_link("views/data.py", label="Go to data upload →", icon="📥")
            st.caption("Your data stays in this browser session and is never stored.")

    st.write("")
    st.subheader("How it works")
    steps = [
        ("📥", "1. Data", "Upload sales history. Columns are auto-detected and validated."),
        ("📈", "2. Forecast", "7 models back-tested per item; the most accurate one is picked automatically."),
        ("📦", "3. Policy", "Safety stock, reorder point and order quantity per item, from your service targets."),
        ("🧮", "4. Optimize", "Limited cash or space? A MILP solver picks the purchase plan that protects the most margin."),
        ("🌪️", "5. What-if", "Simulate supplier delays and demand spikes 1,000 times to see the stock-out risk."),
        ("🧾", "6. Orders", "Download ready-to-send purchase orders grouped by supplier."),
    ]
    cols = st.columns(3)
    for i, (icon, title, text) in enumerate(steps):
        with cols[i % 3]:
            st.markdown(f'<div class="ss-card"><h4>{icon} {title}</h4><p>{text}</p></div>', unsafe_allow_html=True)
            st.write("")
    st.stop()

# ------------------------------------------------------------ dashboard
st.subheader(f"Overview · {st.session_state['dataset_name']}")
fc, pol = ui.get_policy()
k = policy_summary(pol)

c = st.columns(5)
c[0].metric("Items tracked", k["skus"])
c[1].metric("🔴 Reorder now", k["reorder_now"], help="Inventory position is at or below the reorder point.")
c[2].metric("🟠 Reorder soon", k["reorder_soon"])
c[3].metric("Stock value", ui.money(k["stock_value"]))
c[4].metric("🟣 Excess stock", ui.money(k["excess_value"]), help="Value above reorder point + one order lot "
            "on overstocked items: cash that could be freed.")

left, right = st.columns([1.1, 1])
with left:
    counts = pol["status"].value_counts().reindex(list(ui.STATUS)).dropna()
    fig = go.Figure(go.Bar(
        x=counts.values, y=[ui.status_label(s) for s in counts.index], orientation="h",
        marker=dict(color=[ui.STATUS[s][0] for s in counts.index], cornerradius=4),
        text=counts.values.astype(int), textposition="outside",
        hovertemplate="%{y}: %{x} items<extra></extra>",
    ))
    fig.update_layout(title="Stock health by item", height=300, xaxis_title="Items",
                      yaxis=dict(autorange="reversed"), showlegend=False)
    st.plotly_chart(fig, width="stretch")
with right:
    hist = fc.history.sum(axis=1)
    fut = fc.forecast.sum(axis=1)
    fig = go.Figure()
    fig.add_scatter(x=hist.index[-78:], y=hist.values[-78:], name="Actual units", line=dict(color=ui.SERIES[0], width=2))
    fx = [hist.index[-1]] + list(fut.index)
    fy = [hist.values[-1]] + list(fut.values)
    fig.add_scatter(x=fx, y=fy, name="Forecast", line=dict(color=ui.SERIES[1], width=2, dash="dash"))
    fig.update_layout(title="Total demand: history and forecast", height=300, hovermode="x unified",
                      yaxis_title="Units")
    st.plotly_chart(fig, width="stretch")

st.markdown("#### Needs attention")
urgent = pol[pol["status"].isin(["Reorder now", "Reorder soon"])].sort_values("days_to_stockout")
if urgent.empty:
    st.success("Nothing needs reordering right now.")
else:
    show = urgent[["name", "supplier", "abc", "on_hand", "reorder_point", "days_to_stockout", "order_qty", "order_value", "status"]].copy()
    show["status"] = show["status"].map(ui.status_label)
    show.index.name = "SKU"
    st.dataframe(
        show, width="stretch", height=min(420, 38 + 35 * len(show)),
        column_config={
            "name": "Item", "supplier": "Supplier", "abc": "Class",
            "on_hand": st.column_config.NumberColumn("On hand", format="%.0f"),
            "reorder_point": st.column_config.NumberColumn("Reorder point", format="%.0f"),
            "days_to_stockout": st.column_config.NumberColumn("Days to stock-out", format="%.0f"),
            "order_qty": st.column_config.NumberColumn("Suggested qty", format="%.0f"),
            "order_value": st.column_config.NumberColumn(f"Value ({ui.cur().strip()})", format="%.0f"),
            "status": "Status",
        },
    )
c1, c2, c3 = st.columns(3)
c1.page_link("views/policy.py", label="See full inventory policy", icon="📦")
c2.page_link("views/optimizer.py", label="Optimize within a budget", icon="🧮")
c3.page_link("views/orders.py", label="Generate purchase orders", icon="🧾")
