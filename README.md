<div align="center">

# 📦 StockSense

### Inventory and procurement optimizer for small businesses

**Forecast demand → set reorder policy → optimize purchases within budget → stress-test with simulation**

[![CI](https://github.com/YOUR_GITHUB_USERNAME/stocksense/actions/workflows/ci.yml/badge.svg)](https://github.com/jashparikh1105/stocksense/actions/workflows/ci.yml)
[![Live demo](https://img.shields.io/badge/Live%20demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://stocksense.streamlit.app)
![Python](https://img.shields.io/badge/python-3.11%20|%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

<img src="docs/screenshots/1_overview.png" width="90%" alt="StockSense overview dashboard">

</div>

---

## The problem

Most small businesses (distributors, traders, retailers) run purchasing on **intuition**: reorder
when the shelf looks empty, buy more of what sold well last month, fund the biggest sellers first when cash is tight.
That instinct is valuable, but it fails in predictable ways:

* **Stock-outs** on items with lumpy, unpredictable demand, so customers go elsewhere
* **Dead stock** that ties up working capital for months
* **No plan B** when a supplier is late or a big order lands unexpectedly

StockSense turns a business's own sales ledger into decisions it can act on today, using the same operations
research methods large companies use, packaged so any small business can run them from a spreadsheet export.

## What it does

| Step | Question it answers | Method |
|---|---|---|
| **1. Data** | "Can I use my Tally / Excel / Shopify export?" | Auto column-mapping, date-format detection, validation, partial-period handling |
| **2. Forecast** | "How much will I sell?" | 7 models compete per item (Croston, Holt-Winters, ARIMA + Fourier, global XGBoost, ensemble…); rolling-origin back-test with leakage-free selection |
| **3. Policy** | "What should I reorder, when, and how much?" | ABC/XYZ segmentation, safety stock from forecast error + lead-time variability, reorder point, EOQ with pack size and MOQ |
| **4. Optimize** | "I only have ₹X. What do I buy?" | Mixed-integer linear program (OR-Tools / CBC) with budget, warehouse space, MOQ and pack constraints |
| **5. What-if** | "What if my supplier is 2 weeks late, or demand jumps 50%?" | Vectorised Monte Carlo simulation (1,000 futures) with bootstrapped demand; stress-tested reorder points |
| **6. Orders** | "Give me the POs." | Purchase orders grouped by supplier, Excel export |

## Results on the demo datasets

All accuracy figures are **out-of-sample**: models were selected on an earlier window and scored on a later one
they never saw.

| Metric | Electrical distributor (B2B, lumpy) | General store (B2C) |
|---|---|---|
| Demand accuracy over a 12-week replenishment window | **76.7%** | **92.2%** |
| Error reduction vs "same as last year" rule of thumb | **30%** | **24%** |
| Margin protected with 60% of required budget: optimizer vs "fund biggest sellers first" | **67.0% vs 60.2%** | 64.9% vs 64.4% |
| Objective cost (lost margin + overstock + ordering) vs rule of thumb | **15.4% lower** | ≈ equal |

The optimizer matters most when items differ a lot in cost, margin and pack size (the B2B case). With 8 cheap,
similar-margin grocery items there is little to trade off, so instinct is already near-optimal. That is a useful
finding in itself.

> The demo businesses are simulated (3 years of daily transactions with realistic seasonality: Indian
> financial-year-end push, monsoon slowdown, Diwali, lumpy project orders, customer returns). A pilot on real data
> from an electrical trading business is in progress. See [docs/PILOT_GUIDE.md](docs/PILOT_GUIDE.md).

## Screenshots

| Demand forecast with back-test | Model leaderboard |
|---|---|
| <img src="docs/screenshots/2_forecast.png" alt="Forecast page"> | <img src="docs/screenshots/2b_leaderboard.png" alt="Leaderboard"> |
| **Explainable reorder policy** | **ABC-XYZ segmentation** |
| <img src="docs/screenshots/3_policy_explain.png" alt="Policy explanation"> | <img src="docs/screenshots/3b_abc_xyz.png" alt="ABC XYZ"> |
| **Budget optimizer vs rule of thumb** | **Monte Carlo what-if** |
| <img src="docs/screenshots/4_optimizer.png" alt="Optimizer"> | <img src="docs/screenshots/5_whatif.png" alt="What-if simulator"> |

## Quick start

```bash
git clone https://github.com/jashparikh1105/stocksense.git
cd stocksense
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501, click **Load demo data**, and explore. To use your own data, go to **1 · Data** and
upload a CSV/Excel file with at least a date, an item code and a quantity per sale. Templates are downloadable in the app.

### Use the engine without the UI

```python
from stocksense.synth import generate_dataset
from stocksense.data import build_series
from stocksense.forecasting import run_forecast
from stocksense.inventory import compute_policy
from stocksense.optimizer import optimise_orders, OptimizerSettings

sales, products = generate_dataset("electrical")
fc = run_forecast(build_series(sales, "W"))
policy = compute_policy(fc, products)
plan = optimise_orders(policy, OptimizerSettings(budget=300_000))
print(fc.leaderboard(), policy[["reorder_point", "order_qty", "status"]].head(), plan.metrics, sep="\n\n")
```

## Data format

**Sales (required)**: one row per sale or per item per day. Column names are auto-detected (e.g. `Voucher Date`,
`Stock Item`, `Billed Qty` from Tally all map automatically).

| date | sku | quantity | unit_price *(optional)* |
|---|---|---|---|
| 2025-04-01 | CT-RC-200-5 | 10 | 865 |

**Product master (optional, recommended)**: `sku, name, category, supplier, unit_cost, unit_price,
lead_time_days, lead_time_std_days, moq, pack_size, unit_volume, on_hand, on_order`. Anything missing gets a clearly
flagged default that you can edit in the app.

## Project structure

```
stocksense/
├── app.py                    # Streamlit entry point (navigation)
├── views/                    # one file per page
├── stocksense/               # UI-independent engine
│   ├── data.py               # loading, column mapping, validation, time series
│   ├── synth.py              # realistic synthetic businesses
│   ├── forecasting.py        # 7 models, rolling-origin back-test, shrunk selection
│   ├── inventory.py          # ABC/XYZ, safety stock, ROP, EOQ, status
│   ├── optimizer.py          # MILP purchase optimizer + rule-of-thumb baseline
│   ├── simulation.py         # Monte Carlo (s,Q) simulator, stress testing
│   ├── reports.py            # purchase orders, Excel export
│   └── ui.py                 # Streamlit helpers, caching, theme
├── tests/                    # 29 unit + end-to-end tests
├── scripts/smoke_test_pages.py   # drives every page headlessly
├── sample_data/              # demo CSVs to practise the upload flow
└── docs/                     # deployment guide, pilot guide, screenshots
```

## Testing

```bash
pip install pytest
pytest -q                          # unit + end-to-end tests (formulas checked against textbook values)
python scripts/smoke_test_pages.py # renders every page of the app on both demo datasets
```

CI runs both on Python 3.11 and 3.12 for every push.

## Methodology highlights

* **Leakage-free model selection.** Choosing the best model per item on the same window you report accuracy on
  overstates accuracy. StockSense selects on an earlier fold and scores on the latest, and only lets an item
  deviate from the portfolio-best model when the gain is clear (shrunk selection).
* **Safety stock from forecast error**, not raw demand variance, so well-forecast items carry less buffer.
* **Seasonality-aware lead-time demand.** The reorder point integrates the forecast over the lead time, so a
  March peak is anticipated in February.
* **Optimizer vs instinct.** The MILP is benchmarked against the owner's natural heuristic on the same objective,
  so the value of optimization is a number, not a claim.
* **Simulation as a check on the maths.** The normal approximation behind safety stock is verified by a
  distribution-free bootstrap simulation.

Full details, formulas, assumptions and references are on the in-app **Methodology** page.

## Deployment

See **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)** for step-by-step guides: GitHub, Streamlit Community Cloud
(free), Hugging Face Spaces (Docker) and Render.

## Roadmap

- [ ] Pilot results on real data from an electrical trading business
- [ ] Censored-demand correction (estimate true demand during past stock-outs)
- [ ] Multi-echelon / multi-warehouse support
- [ ] Supplier comparison (price vs lead time vs reliability)
- [ ] Scheduled email of the weekly reorder list

## License

MIT. See [LICENSE](LICENSE).

---

*Built by **JASH PARIKH** *
