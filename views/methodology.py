import streamlit as st

from stocksense import ui

ui.setup_page()
st.title("📐 Methodology")
st.caption("How StockSense turns sales history into decisions, and the assumptions behind each step.")

st.markdown(r"""
StockSense chains four classic operations research and analytics techniques:

**Forecast → Policy → Optimize → Simulate**

---

### 1. Demand forecasting

Sales are aggregated to weekly (or monthly) buckets. Partial first and last periods are dropped so that an
unfinished week is not mistaken for a demand collapse. Seven candidate models compete:

| Model | Why it's included |
|---|---|
| Seasonal naive | Benchmark: "same as last year". Any model must beat this. |
| Moving average | Robust for flat, noisy demand. |
| Croston (SBA) | Designed for **intermittent** demand (many zero periods), common in B2B and spare parts. |
| Holt-Winters (ETS) | Damped trend + additive seasonality. |
| ARIMA + Fourier | ARIMA errors with Fourier terms for yearly seasonality (dynamic harmonic regression), order chosen by AIC. |
| XGBoost (global) | One gradient-boosted model across *all* items on scaled lags, rolling means and calendar terms, forecast recursively. It learns shared patterns from many items. |
| Ensemble | Equal-weight average of Croston, ARIMA and XGBoost. Forecast combination is consistently robust (M-competitions). |

**Evaluation.** Rolling-origin back-testing with two folds. Accuracy is measured by
$\text{WAPE} = \sum|y-\hat y| / \sum y$ (robust to zeros), MASE and bias.

**Selection without leakage.** The portfolio-best model is the default. An item gets its own specialist model
only if it beats the default by a clear margin (10%) on pooled hold-out error. This *shrunk selection* avoids
chasing noise in short windows. The reported "auto-select" accuracy is **out-of-sample**: models are chosen on
the earlier fold and scored on the latest fold.

---

### 2. Inventory policy: continuous review (s, Q)

For each item, with daily demand $d$, lead time $L$ (std $\sigma_L$), review period $R$ and forecast-error
standard deviation per day $\sigma_d$ (from the hold-out RMSE of the chosen model):

$$\sigma_{LTD} = \sqrt{(L+R)\,\sigma_d^2 + d^2\,\sigma_L^2}$$

$$SS = z_{\alpha}\,\sigma_{LTD} \qquad ROP = D_{L+R} + SS \qquad EOQ = \sqrt{\frac{2\,D\,S}{h\,c}}$$

* $D_{L+R}$ integrates the **forecast** over the lead time, so seasonal ramps are anticipated.
* Using forecast error rather than raw demand variability means a well-forecast item needs less safety stock.
* Service targets differ by **ABC class** (Pareto on sales value). **XYZ** (coefficient of variation) flags erratic items.
* EOQ is rounded up to **pack size** and **MOQ**. Order quantity = order-up-to level $(ROP + EOQ)$ minus inventory position.
* Expected fill rate $= 1 - \sigma_{LTD}\,G(z)/Q$, where $G$ is the standard normal loss function.

---

### 3. Budget and space optimization (MILP)

When the recommended orders exceed the budget or free warehouse space, StockSense solves:

$$\min \sum_i p_i u_i + \sum_i h_i o_i + \sum_i S y_i$$
$$\text{s.t.}\;\; u_i \ge T_i - q_i,\; o_i \ge q_i - T_i,\; \sum c_i q_i \le B,\; \sum v_i q_i \le V,\;
\text{MOQ}_i y_i \le q_i \le U_i y_i,\; q_i = \text{pack}_i\, n_i,\; n_i \in \mathbb{Z}_{\ge 0},\; y_i\in\{0,1\}$$

$p_i$ is the stock-out penalty per unit (gross margin + goodwill, weighted by ABC class). The solver (CBC via
Google OR-Tools) returns a provably optimal plan, compared against the owner's rule of thumb:
*"fund the biggest sellers first"*.

---

### 4. Monte Carlo what-if simulation

A day-by-day simulation of the (s, Q) policy with lost sales and random lead times, vectorised across 1,000
futures. Demand is **bootstrapped** from the item's own daily history, rescaled to the forecast level, which
preserves real lumpiness without assuming a distribution (a negative binomial is used if data isn't daily).
Scenarios add supplier delays, demand spikes, or extra lead-time variability. A bisection search finds the
**stress-tested reorder point** that restores the target fill rate under the scenario.

---

### Assumptions and limitations

* Historical sales stand in for demand. Past stock-outs (censored demand) make demand look lower than it was.
* Items are planned independently; substitution and joint-replenishment discounts are not modelled.
* Lead-time demand uses a normal approximation for safety stock. The simulator does not, and it is the check
  on that approximation.
* Costs (holding rate, order cost) are user inputs and should be calibrated to the business.

### References

* Silver, Pyke & Thomas, *Inventory and Production Management in Supply Chains*, 4th ed.
* Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*, 3rd ed. (otexts.com/fpp3)
* Syntetos & Boylan (2005), "The accuracy of intermittent demand estimates", *IJF*.
* Makridakis, Spiliotis & Assimakopoulos (2020), "The M4 Competition", *IJF*.
""")
