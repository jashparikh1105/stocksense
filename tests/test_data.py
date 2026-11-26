import numpy as np
import pandas as pd
import pytest

from stocksense.data import (PRODUCT_FIELDS, SALES_FIELDS, auto_map_columns, build_products, build_series,
                             clean_sales, is_daily_granular)


def test_auto_map_tally_style_headers():
    m = auto_map_columns(["Voucher Date", "Stock Item", "Billed Qty", "Rate", "Amount"], SALES_FIELDS)
    assert m == {"date": "Voucher Date", "sku": "Stock Item", "quantity": "Billed Qty", "unit_price": "Rate"}


def test_auto_map_shopify_style_headers():
    m = auto_map_columns(["Created at", "Lineitem sku", "Lineitem quantity", "Lineitem price"], SALES_FIELDS)
    assert m["date"] == "Created at" and m["quantity"] == "Lineitem quantity" and m["unit_price"] == "Lineitem price"
    assert m["sku"] == "Lineitem sku"


def test_auto_map_product_master():
    m = auto_map_columns(["Item Code", "Description", "Cost Price", "Lead Time", "Closing Stock", "MOQ"],
                         PRODUCT_FIELDS)
    assert m["sku"] == "Item Code" and m["unit_cost"] == "Cost Price"
    assert m["lead_time_days"] == "Lead Time" and m["on_hand"] == "Closing Stock" and m["moq"] == "MOQ"


def test_clean_sales_dayfirst_numbers_and_returns():
    raw = pd.DataFrame({
        "d": ["13/01/2025", "02/02/2025", "bad", "03/02/2025"],
        "item": ["A", "B", "A", " "],
        "q": ["1,200", "(3)", "5", "2"],
    })
    df, rep = clean_sales(raw, {"date": "d", "sku": "item", "quantity": "q"}, date_format="dayfirst")
    assert rep.dropped_bad_date == 1 and rep.dropped_missing_sku == 1
    assert df.loc[0, "date"] == pd.Timestamp("2025-01-13")
    assert df.loc[1, "date"] == pd.Timestamp("2025-02-02")
    assert df["quantity"].tolist() == [1200.0, -3.0]
    df2, _ = clean_sales(raw, {"date": "d", "sku": "item", "quantity": "q"}, "dayfirst", returns="drop")
    assert (df2["quantity"] >= 0).all()


def test_auto_date_detects_dayfirst():
    raw = pd.DataFrame({"d": [f"{d:02d}/03/2025" for d in range(1, 29)], "s": "A", "q": 1})
    df, _ = clean_sales(raw, {"date": "d", "sku": "s", "quantity": "q"})
    assert df["date"].dt.month.eq(3).all()


def test_missing_required_mapping_raises():
    with pytest.raises(ValueError):
        clean_sales(pd.DataFrame({"a": [1]}), {"date": "a", "sku": None, "quantity": None})


def test_build_series_drops_partial_weeks_and_fills_zeros():
    # Wed 1 Jan 2025 .. Wed 29 Jan 2025: first and last weeks are partial
    dates = pd.date_range("2025-01-01", "2025-01-29", freq="D")
    sales = pd.DataFrame({"date": dates, "sku": "A", "quantity": 1.0})
    sales = pd.concat([sales, pd.DataFrame({"date": [pd.Timestamp("2025-01-08")], "sku": ["B"], "quantity": [5.0]})])
    w = build_series(sales, "W")
    assert w.index[0] == pd.Timestamp("2025-01-06")   # first full Monday-week
    assert w.index[-1] == pd.Timestamp("2025-01-20")  # week of 27th is partial -> dropped
    assert (w["A"] == 7).all()
    assert w["B"].tolist() == [5.0, 0.0, 0.0]


def test_net_returns_clipped_at_zero():
    sales = pd.DataFrame({"date": pd.to_datetime(["2025-01-06", "2025-01-07", "2025-01-13", "2025-01-19"]),
                          "sku": "A", "quantity": [2.0, -5.0, 3.0, 0.0]})
    w = build_series(sales, "W", drop_partial=False)
    assert w["A"].tolist() == [0.0, 3.0]


def test_build_products_defaults_and_price_from_sales():
    sales = pd.DataFrame({"date": pd.to_datetime(["2025-01-01"] * 2), "sku": ["A", "B"], "quantity": [1, 2],
                          "unit_price": [100.0, np.nan]})
    prod, notes = build_products(sales, default_margin=0.2)
    a = prod.set_index("sku").loc["A"]
    assert a["unit_price"] == 100 and a["unit_cost"] == pytest.approx(80)
    assert a["lead_time_days"] == 14 and a["pack_size"] == 1
    assert notes  # user is told defaults were used


def test_is_daily_granular():
    d = pd.DataFrame({"date": pd.date_range("2025-01-01", periods=60), "sku": "A", "quantity": 1})
    m = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=40, freq="MS"), "sku": "A", "quantity": 1})
    assert is_daily_granular(d) and not is_daily_granular(m)


def test_end_to_end_tally_style_csv_and_excel(tmp_path):
    """A messy export (dd-mm-yyyy, commas in numbers, returns, extra columns)
    flows through read -> map -> clean -> products -> series -> forecast -> policy."""
    from stocksense.data import read_table
    from stocksense.forecasting import ForecastConfig, run_forecast
    from stocksense.inventory import compute_policy
    from stocksense.synth import generate_dataset

    sales, _ = generate_dataset("electrical", years=1.5, seed=1)
    sales = sales[sales["sku"].isin(sales["sku"].unique()[:5])]
    export = pd.DataFrame({
        "Voucher Date": sales["date"].dt.strftime("%d-%m-%Y"),
        "Voucher No": range(len(sales)),
        "Stock Item": sales["sku"],
        "Billed Qty": sales["quantity"].map(lambda q: f"{q:,.0f}"),
        "Rate": sales["unit_price"],
    })
    csv_path = tmp_path / "daybook.csv"
    export.to_csv(csv_path, index=False)
    xlsx_path = tmp_path / "daybook.xlsx"
    export.to_excel(xlsx_path, index=False)
    for path in (csv_path, xlsx_path):
        with open(path, "rb") as fh:
            raw = read_table(SimpleUpload(path.name, fh.read()))
        mapping = auto_map_columns(list(raw.columns), SALES_FIELDS)
        clean, rep = clean_sales(raw, mapping)
        assert rep.rows_out == len(sales) and rep.dropped_bad_date == 0
        assert clean["date"].min() == sales["date"].min()
        prod, _ = build_products(clean)
        res = run_forecast(build_series(clean, "W"),
                           ForecastConfig(horizon=6, test_periods=6, models=["moving_average", "croston_sba"]), n_jobs=1)
        pol = compute_policy(res, prod)
        assert len(pol) == 5 and pol["reorder_point"].ge(0).all()


class SimpleUpload:
    def __init__(self, name, data):
        self.name, self._d = name, data

    def getvalue(self):
        return self._d
