import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from stocksense import ui
from stocksense.data import (PRODUCT_FIELDS, REQUIRED_SALES, SALES_FIELDS, auto_map_columns,
                             build_products, clean_sales, read_table, templates)
from stocksense.synth import PROFILES

ui.setup_page()
st.title("📥 Data")
st.caption("Bring your sales history (required) and a product master (optional but recommended).")

tab_up, tab_demo, tab_prod, tab_health = st.tabs(
    ["Upload your data", "Demo datasets", "Product master (edit)", "Data health"])

# ------------------------------------------------------------------ upload
with tab_up:
    st.markdown("**Step 1 · Sales history** - one row per sale or per day per item. "
                "Needs a date, an item code/name and a quantity. Price is optional.")
    s_tpl, p_tpl = templates()
    c1, c2, _ = st.columns([1, 1, 2])
    c1.download_button("Sales template (CSV)", s_tpl.to_csv(index=False), "sales_template.csv")
    c2.download_button("Product template (CSV)", p_tpl.to_csv(index=False), "products_template.csv")

    sales_file = st.file_uploader("Sales file (CSV or Excel)", type=["csv", "xlsx", "xls"], key="sales_file")
    if sales_file is not None:
        try:
            raw = read_table(sales_file)
        except Exception as e:  # noqa: BLE001
            st.error(f"Could not read the file: {e}")
            st.stop()
        st.dataframe(raw.head(8), width="stretch")
        guess = auto_map_columns(list(raw.columns), SALES_FIELDS)
        st.markdown("**Map your columns** (auto-detected, change if wrong)")
        opts = ["-"] + list(raw.columns)
        cols = st.columns(4)
        mapping = {}
        labels = {"date": "Date *", "sku": "Item / SKU *", "quantity": "Quantity *", "unit_price": "Unit price"}
        for i, f in enumerate(SALES_FIELDS):
            g = guess.get(f)
            sel = cols[i].selectbox(labels[f], opts, index=opts.index(g) if g in opts else 0, key=f"map_{f}")
            mapping[f] = None if sel == "-" else sel
        c1, c2 = st.columns(2)
        date_fmt = c1.radio("Date format", ["auto", "dayfirst", "monthfirst"], horizontal=True,
                            format_func={"auto": "Auto-detect", "dayfirst": "DD/MM/YYYY",
                                         "monthfirst": "MM/DD/YYYY"}.get)
        returns = c2.radio("Negative quantities (returns)", ["net", "drop"], horizontal=True,
                           format_func={"net": "Net against sales", "drop": "Ignore"}.get)

        st.markdown("**Step 2 · Product master (optional)** - costs, lead times, pack sizes, stock on hand.")
        prod_file = st.file_uploader("Product file (CSV or Excel)", type=["csv", "xlsx", "xls"], key="prod_file")
        prod_raw, prod_map = None, None
        if prod_file is not None:
            prod_raw = read_table(prod_file)
            pguess = auto_map_columns(list(prod_raw.columns), PRODUCT_FIELDS)
            with st.expander("Product column mapping", expanded=True):
                popts = ["-"] + list(prod_raw.columns)
                pcols = st.columns(4)
                prod_map = {}
                for i, f in enumerate(PRODUCT_FIELDS):
                    g = pguess.get(f)
                    sel = pcols[i % 4].selectbox(f, popts, index=popts.index(g) if g in popts else 0, key=f"pmap_{f}")
                    prod_map[f] = None if sel == "-" else sel
                if not prod_map.get("sku"):
                    st.warning("Map the SKU column of the product file, or it will be ignored.")
                    prod_raw = None

        margin = st.slider("Assumed gross margin when cost is missing", 0.05, 0.6, 0.25, 0.05)
        if st.button("✅ Validate and load", type="primary"):
            missing = [f for f in REQUIRED_SALES if not mapping.get(f)]
            if missing:
                st.error(f"Please map: {', '.join(missing)}")
            else:
                try:
                    sales, rep = clean_sales(raw, mapping, date_fmt, returns)
                except Exception as e:  # noqa: BLE001
                    st.error(str(e))
                    st.stop()
                if not rep.ok:
                    st.error("No valid rows after cleaning. Check the column mapping and date format.")
                    st.stop()
                products, notes = build_products(sales, prod_raw, prod_map, margin)
                ui.set_dataset(sales, products, getattr(sales_file, "name", "Uploaded data"))
                st.session_state["validation"] = (rep, notes)
                st.success(f"Loaded {rep.rows_out:,} rows, {rep.n_skus} items, "
                           f"{rep.start:%d %b %Y} to {rep.end:%d %b %Y}.")
                for w in rep.warnings + notes:
                    st.warning(w)
                if rep.dropped_bad_date or rep.dropped_missing_sku or rep.dropped_bad_qty:
                    st.info(f"Dropped rows: {rep.dropped_bad_date} bad dates, {rep.dropped_missing_sku} "
                            f"missing item, {rep.dropped_bad_qty} non-numeric quantity. "
                            f"{rep.negative_rows} return rows found.")

# ------------------------------------------------------------------ demo
with tab_demo:
    st.write("Explore StockSense with a realistic simulated business (3 years of daily sales).")
    for key, desc in PROFILES.items():
        c1, c2 = st.columns([4, 1])
        c1.markdown(f"**{desc.split(' - ')[0]}** - {desc.split(' - ')[1]}")
        if c2.button("Load", key=f"demo_{key}", width="stretch"):
            ui.load_demo(key)
            st.success(f"Loaded demo: {desc.split(' - ')[0]}")
    if ui.has_data() and st.session_state["dataset_name"].startswith("Demo"):
        s = st.session_state["sales"]
        st.download_button("Download this demo's sales as CSV (to practise the upload flow)",
                           s.to_csv(index=False), "demo_sales.csv")
        st.download_button("Download this demo's product master", st.session_state["products"].to_csv(index=False),
                           "demo_products.csv")

# ------------------------------------------------------------------ product editor
with tab_prod:
    if not ui.has_data():
        st.info("Load data first.")
    else:
        st.write("Edit costs, lead times, pack sizes and **current stock** directly. Changes apply to every page.")
        cfg = {
            "sku": st.column_config.TextColumn("SKU", disabled=True),
            "unit_cost": st.column_config.NumberColumn("Unit cost", min_value=0.0, format="%.2f"),
            "unit_price": st.column_config.NumberColumn("Unit price", min_value=0.0, format="%.2f"),
            "lead_time_days": st.column_config.NumberColumn("Lead time (days)", min_value=0.0),
            "lead_time_std_days": st.column_config.NumberColumn("Lead time std (days)", min_value=0.0,
                                                                help="How many days deliveries typically vary."),
            "moq": st.column_config.NumberColumn("MOQ", min_value=0.0),
            "pack_size": st.column_config.NumberColumn("Pack size", min_value=1.0),
            "unit_volume": st.column_config.NumberColumn("Space per unit", min_value=0.0,
                                                         help="Any unit (litres, shelf slots, cbm). Used for storage limits."),
            "on_hand": st.column_config.NumberColumn("On hand", min_value=0.0),
            "on_order": st.column_config.NumberColumn("On order", min_value=0.0),
        }
        edited = st.data_editor(st.session_state["products"], column_config=cfg, width="stretch",
                                hide_index=True, num_rows="fixed", key="prod_editor", height=480)
        if st.button("💾 Save changes", type="primary"):
            st.session_state["products"] = edited.reset_index(drop=True)
            st.session_state.pop("opt_result", None)
            st.success("Saved. Policies and plans will update.")
        ui.df_download(st.session_state["products"], "Download product master", "products.csv", index=False)

# ------------------------------------------------------------------ health
with tab_health:
    if not ui.has_data():
        st.info("Load data first.")
    else:
        sales = st.session_state["sales"]
        hist = ui.get_history()
        c = st.columns(4)
        c[0].metric("Rows", f"{len(sales):,}")
        c[1].metric("Items", sales["sku"].nunique())
        c[2].metric("History", f"{(sales['date'].max() - sales['date'].min()).days / 30.4:.0f} months")
        c[3].metric("Complete periods", f"{len(hist)} {'weeks' if ui.fc_config().freq == 'W' else 'months'}")
        zero_share = (hist == 0).mean().sort_values(ascending=False)
        top = hist.sum().sort_values(ascending=False)
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Bar(x=top.values[:15], y=top.index[:15], orientation="h",
                                   marker=dict(color=ui.SERIES[0], cornerradius=4),
                                   hovertemplate="%{y}: %{x:,.0f} units<extra></extra>"))
            fig.update_layout(title="Top 15 items by units sold", height=420, yaxis=dict(autorange="reversed"),
                              xaxis_title="Units")
            st.plotly_chart(fig, width="stretch")
        with c2:
            fig = go.Figure(go.Histogram(x=zero_share.values * 100, nbinsx=20,
                                         marker=dict(color=ui.SERIES[0], line=dict(color="white", width=2)),
                                         hovertemplate="%{x}% zero periods: %{y} items<extra></extra>"))
            fig.update_layout(title="Demand intermittency (share of periods with zero sales)", height=420,
                              xaxis_title="% of periods with no sales", yaxis_title="Items")
            st.plotly_chart(fig, width="stretch")
            st.caption("Items with many zero periods (> 30%) are *intermittent*. StockSense uses Croston's "
                       "method and bootstrapped simulation for these instead of assuming smooth demand.")
        if "validation" in st.session_state:
            rep, notes = st.session_state["validation"]
            with st.expander("Last upload validation report"):
                st.json({k: str(v) for k, v in rep.__dict__.items()})
                for n in notes:
                    st.write("•", n)
