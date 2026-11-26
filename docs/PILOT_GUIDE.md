# Running a pilot with real business data

StockSense works on any business's data. This guide describes how to run a rigorous pilot, for example
on a family electrical trading business, so the results are credible enough to report.

## 1. Collect the data (about 1 hour with the business owner)

**Sales history** (minimum 12 months, ideally 24-36):

* From **Tally Prime / ERP 9**: open the *Sales Register* (under Account Books) or a stock item's voucher list,
  set the period, show item-wise detail, and use **Export** to Excel/CSV. Menu names vary slightly by version.
  You need date, stock item and quantity per line.
* From **Busy / Marg / Zoho**: any item-wise sales report export works.
* From **paper or Excel**: a sheet with `date, item, quantity` per invoice line is enough.

**Product master** (one row per item). Ask the owner, or pull from the stock summary:

| Field | How to get it |
|---|---|
| unit_cost | Latest purchase rate |
| unit_price | Typical selling rate |
| lead_time_days | "When you order from this supplier, how many days until it arrives?" |
| lead_time_std_days | "How many days early or late is it usually?" |
| moq / pack_size | From supplier price lists |
| on_hand / on_order | Stock summary on the pilot start date + open purchase orders |

**Privacy:** keep real files in `data/private/` (git-ignored) or upload them through the app, which doesn't
store them. Never push real data to GitHub. For anything public, anonymise item names (e.g. `CT-200A` → `ITEM-017`).

## 2. Back-test: would StockSense have done better? (offline, 1 day)

Use history to replay decisions:

1. Pick a cutoff date ~6 months before today. Load only data **up to the cutoff**.
2. Record StockSense's forecast, reorder points and recommended stock levels as of the cutoff.
3. Compare with what actually happened in the following 6 months:
   * **Forecast accuracy**: StockSense vs the owner's usual method (e.g. "order what we sold last month").
   * **Stock-outs**: days or orders where the item was out of stock (check for zero stock in the stock register,
     or ask about lost orders).
   * **Excess**: stock value above a reasonable cover (e.g. > 120 days) at month-ends.
4. Simulate the policy on the actual demand (What-if page with the real history) and compare fill rate and average
   inventory value against what the business actually held.

## 3. Live shadow pilot (4-8 weeks)

* Every week, export the latest sales and stock, run StockSense, and write down its reorder list.
* The owner orders as usual. Record what he ordered, and why when it differs.
* At the end, compare: stock-outs avoided, capital tied up, ordering effort, and cases where his judgement beat the
  model (and why: customer knowledge, upcoming projects, price changes). These are features for v2.

## 4. Metrics to report

| Metric | Definition |
|---|---|
| Forecast accuracy | 1 - WAPE on 4/8/12-week totals, vs the owner's baseline |
| Fill rate | Units shipped from stock ÷ units demanded |
| Inventory value | Average stock value (₹), and days of cover |
| Excess stock freed | ₹ above policy maximum that could be liquidated or not re-bought |
| Budget efficiency | Margin protected per ₹ spent, optimizer vs actual purchases |

## 5. Write-up template (for README / SOP)

> *I piloted StockSense on [N] SKUs of [business type] using [X] months of sales data. In a back-test over
> [period], forecast error fell by [Y]% versus the existing method, the simulated fill rate rose from [A]% to [B]%,
> and the policy would have held [Z]% less inventory value (₹[amount]). The biggest gains came from [insight,
> e.g. slow-moving high-rating CTs that were over-stocked while fast-moving accessories ran out]. Where the
> owner's intuition outperformed the model, [explain], which led me to [feature / research question].*

Report honestly, including where the model lost. A careful negative result is more convincing than an
implausible 40% saving.
