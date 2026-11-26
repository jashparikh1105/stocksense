import plotly.graph_objects as go
import streamlit as st

from stocksense import ui
from stocksense.reports import build_purchase_orders, purchase_order_workbook

ui.setup_page()
st.title("🧾 Purchase orders")
st.caption("Ready-to-send purchase orders grouped by supplier.")
ui.require_data()

fc, pol = ui.get_policy()
res = st.session_state.get("opt_result")
options = ["Policy recommendation (unconstrained)"]
if res is not None and len(res.plan):
    options.insert(0, "Optimized plan (within budget)")
src = st.radio("Source", options, horizontal=True)

if src.startswith("Optimized"):
    lines = res.plan.rename(columns={"optimised_qty": "qty"})
else:
    lines = pol[pol["order_qty"] > 0].rename(columns={"order_qty": "qty"})
    if res is None:
        st.caption("Tip: run the Budget optimizer to get a plan that fits your cash and space limits.")

pos = build_purchase_orders(lines, "qty")
if pos.empty:
    st.success("Nothing to order right now.")
    st.stop()

st.markdown("Adjust quantities if needed before downloading:")
edited = st.data_editor(pos, width="stretch", hide_index=True, height=420, key="po_edit",
                        disabled=["po_number", "supplier", "sku", "name", "unit_cost", "line_total"],
                        column_config={
                            "po_number": "PO number", "supplier": "Supplier", "sku": "SKU", "name": "Item",
                            "quantity": st.column_config.NumberColumn("Quantity", min_value=0.0, step=1.0),
                            "unit_cost": st.column_config.NumberColumn("Unit cost", format="%.2f"),
                            "line_total": st.column_config.NumberColumn("Line total", format="%.0f"),
                        })
edited["line_total"] = edited["quantity"] * edited["unit_cost"]
edited = edited[edited["quantity"] > 0]

summ = edited.groupby(["po_number", "supplier"]).agg(lines=("sku", "count"), value=("line_total", "sum")).reset_index()
c = st.columns(3)
c[0].metric("Purchase orders", len(summ))
c[1].metric("Order lines", int(summ["lines"].sum()))
c[2].metric("Total value", ui.money(summ["value"].sum()))

fig = go.Figure(go.Bar(x=summ["value"], y=summ["supplier"], orientation="h",
                       marker=dict(color=ui.SERIES[0], cornerradius=4),
                       text=[ui.money(v) for v in summ["value"]], textposition="outside",
                       hovertemplate="%{y}: %{x:,.0f}<extra></extra>"))
fig.update_layout(height=80 + 50 * len(summ), title="Order value by supplier", yaxis=dict(autorange="reversed"),
                  xaxis_title=f"Value ({ui.cur().strip()})")
st.plotly_chart(fig, width="stretch")

xlsx = purchase_order_workbook(edited, pol, st.session_state.get("business_name", "My Business"), ui.cur())
c1, c2 = st.columns(2)
c1.download_button("⬇️ Download purchase orders (Excel)", xlsx, "stocksense_purchase_orders.xlsx",
                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary",
                   width="stretch")
c2.download_button("⬇️ Download as CSV", edited.to_csv(index=False), "stocksense_purchase_orders.csv",
                   width="stretch")
st.caption("The Excel file contains a summary sheet, one sheet per supplier PO, and the full policy for reference.")
