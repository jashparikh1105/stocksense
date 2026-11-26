"""StockSense - entry point.  Run with:  streamlit run app.py"""

import streamlit as st

st.set_page_config(page_title="StockSense - Inventory & Procurement Optimizer", page_icon="📦",
                   layout="wide", initial_sidebar_state="expanded")

pages = {
    "StockSense": [
        st.Page("views/home.py", title="Home", icon="🏠", default=True),
        st.Page("views/data.py", title="1 · Data", icon="📥"),
    ],
    "Analyse": [
        st.Page("views/forecast.py", title="2 · Demand forecast", icon="📈"),
        st.Page("views/policy.py", title="3 · Inventory policy", icon="📦"),
    ],
    "Decide": [
        st.Page("views/optimizer.py", title="4 · Budget optimizer", icon="🧮"),
        st.Page("views/whatif.py", title="5 · What-if simulator", icon="🌪️"),
        st.Page("views/orders.py", title="6 · Purchase orders", icon="🧾"),
    ],
    "About": [
        st.Page("views/methodology.py", title="Methodology", icon="📐"),
    ],
}
st.navigation(pages).run()
