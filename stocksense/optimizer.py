"""Budget- and space-constrained purchase optimisation (mixed-integer LP).

When cash or warehouse space is tight, a small business cannot place every
recommended order. The question becomes: *which* items, and how many, give
the most protection for the money?

Model (solved with OR-Tools / CBC):

    decision   n_i  integer packs ordered      (q_i = pack_i * n_i)
               y_i  binary, 1 if SKU i is ordered
               u_i  units short of target      (>= 0)
               o_i  units above target         (>= 0)

    minimise   sum_i  p_i * u_i                     lost margin + goodwill
             + sum_i  h_i * o_i                     overstock holding cost
             + sum_i  S   * y_i                     fixed cost per order line

    s.t.       u_i >= T_i - q_i,   o_i >= q_i - T_i  (deviation from target T_i)
               sum_i c_i q_i            <= Budget
               sum_i v_i q_i            <= free storage space
               q_i >= MOQ_i * y_i,   q_i <= U_i * y_i
               q_i <= max_i                      (no more than 2x target)

T_i is the policy's recommended order quantity. p_i (penalty per unit short)
is the unit's gross margin plus a goodwill share of price, weighted by ABC
class, so the optimiser protects high-value, high-margin items first.

A "rule of thumb" baseline - fund the biggest sellers first until money runs
out - is computed on the same objective, so the value of optimisation can be
reported as a concrete number.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class OptimizerSettings:
    budget: float = 500_000.0
    storage_capacity: float | None = None   # total space in the same unit as unit_volume
    goodwill_share: float = 0.10            # extra stock-out penalty as share of price
    class_weights: dict[str, float] = field(default_factory=lambda: {"A": 1.3, "B": 1.0, "C": 0.8})
    holding_rate: float = 0.24
    overstock_months: float = 3.0           # months of holding charged per unit above target
    order_cost: float = 500.0
    time_limit_s: int = 20
    include_soon: bool = True               # also consider "Reorder soon" items


@dataclass
class OptimizerResult:
    plan: pd.DataFrame
    status: str
    objective: float
    baseline_objective: float
    spend: float
    baseline_spend: float
    space_used: float
    free_space: float | None
    unconstrained_spend: float
    metrics: dict


def _prepare(pol: pd.DataFrame, st: OptimizerSettings) -> pd.DataFrame:
    df = pol.copy()
    if st.include_soon:
        # for "soon" items, target the lot that would be placed at the reorder point
        soon = df["status"] == "Reorder soon"
        df.loc[soon, "order_qty"] = df.loc[soon, "order_qty_lot"]
    df = df[df["order_qty"] > 0].copy()
    if df.empty:
        return df
    w = df["abc"].map(st.class_weights).fillna(1.0)
    margin = (df["unit_price"] - df["unit_cost"]).clip(lower=0)
    df["penalty"] = (margin + st.goodwill_share * df["unit_price"]) * w
    df["overstock_cost"] = df["unit_cost"] * st.holding_rate * st.overstock_months / 12
    df["target"] = df["order_qty"]
    return df


def _objective(df: pd.DataFrame, q: np.ndarray, st: OptimizerSettings) -> float:
    T = df["target"].values
    short = np.maximum(T - q, 0)
    over = np.maximum(q - T, 0)
    lines = (q > 0).sum()
    return float((df["penalty"].values * short).sum() + (df["overstock_cost"].values * over).sum()
                 + st.order_cost * lines)


def rule_of_thumb(df: pd.DataFrame, budget: float, free_space: float | None) -> np.ndarray:
    """Fund full targets in order of annual sales value until budget/space run out."""
    order = (df["annual_demand"] * df["unit_price"]).sort_values(ascending=False).index
    q = pd.Series(0.0, index=df.index)
    money, space = budget, (free_space if free_space is not None else np.inf)
    for sku in order:
        t = df.at[sku, "target"]
        cost = t * df.at[sku, "unit_cost"]
        vol = t * df.at[sku, "unit_volume"]
        if cost <= money + 1e-9 and vol <= space + 1e-9:
            q[sku] = t
            money -= cost
            space -= vol
    return q.values


def optimise_orders(pol: pd.DataFrame, settings: OptimizerSettings | None = None) -> OptimizerResult:
    from ortools.linear_solver import pywraplp

    st = settings or OptimizerSettings()
    df = _prepare(pol, st)
    empty_metrics = dict(target_units=0, ordered_units=0, target_coverage=1.0, lines=0)
    if df.empty:
        return OptimizerResult(df, "NOTHING_TO_ORDER", 0, 0, 0, 0, 0, None, 0, empty_metrics)

    if st.storage_capacity is not None:
        used = float((pol["unit_volume"] * (pol["on_hand"] + pol["on_order"])).sum())
        free_space = max(0.0, st.storage_capacity - used)
    else:
        free_space = None

    solver = pywraplp.Solver.CreateSolver("CBC") or pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        raise RuntimeError("No MILP solver available in OR-Tools")
    solver.SetTimeLimit(int(st.time_limit_s * 1000))

    n, y, u, o, q = {}, {}, {}, {}, {}
    for sku, r in df.iterrows():
        pack = max(r["pack_size"], 1.0)
        max_q = max(2 * r["target"], r["moq"], pack)
        max_n = int(np.ceil(max_q / pack))
        n[sku] = solver.IntVar(0, max_n, f"n_{sku}")
        y[sku] = solver.BoolVar(f"y_{sku}")
        u[sku] = solver.NumVar(0, solver.infinity(), f"u_{sku}")
        o[sku] = solver.NumVar(0, solver.infinity(), f"o_{sku}")
        q[sku] = pack * n[sku]
        solver.Add(u[sku] >= r["target"] - q[sku])
        solver.Add(o[sku] >= q[sku] - r["target"])
        solver.Add(q[sku] >= r["moq"] * y[sku])
        solver.Add(q[sku] <= max_n * pack * y[sku])

    solver.Add(solver.Sum([df.at[s, "unit_cost"] * q[s] for s in df.index]) <= st.budget)
    if free_space is not None:
        solver.Add(solver.Sum([df.at[s, "unit_volume"] * q[s] for s in df.index]) <= free_space)

    solver.Minimize(solver.Sum(
        [df.at[s, "penalty"] * u[s] + df.at[s, "overstock_cost"] * o[s] + st.order_cost * y[s]
         for s in df.index]))
    code = solver.Solve()
    status = {pywraplp.Solver.OPTIMAL: "OPTIMAL", pywraplp.Solver.FEASIBLE: "FEASIBLE (time limit)",
              pywraplp.Solver.INFEASIBLE: "INFEASIBLE"}.get(code, f"STATUS_{code}")

    if code in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        qv = np.array([max(df.at[s, "pack_size"], 1.0) * round(n[s].solution_value()) for s in df.index])
    else:
        qv = np.zeros(len(df))

    base_q = rule_of_thumb(df, st.budget, free_space)
    plan = df[["name", "supplier", "abc", "status", "unit_cost", "unit_price", "pack_size", "moq",
               "unit_volume", "target", "penalty"]].copy()
    plan["optimised_qty"] = qv
    plan["rule_of_thumb_qty"] = base_q
    plan["optimised_value"] = qv * plan["unit_cost"]
    plan["coverage"] = np.where(plan["target"] > 0, np.minimum(qv / plan["target"], 1.0), 1.0)
    plan["units_short"] = np.maximum(plan["target"] - qv, 0)
    plan["margin_at_risk"] = plan["units_short"] * plan["penalty"]

    obj = _objective(df, qv, st)
    base_obj = _objective(df, base_q, st)
    metrics = dict(
        target_units=float(df["target"].sum()),
        ordered_units=float(qv.sum()),
        target_coverage=float(np.minimum(qv, df["target"].values).sum() / max(df["target"].sum(), 1e-9)),
        value_coverage=float((np.minimum(qv, df["target"].values) * df["penalty"].values).sum()
                             / max((df["target"] * df["penalty"]).sum(), 1e-9)),
        baseline_value_coverage=float((np.minimum(base_q, df["target"].values) * df["penalty"].values).sum()
                                      / max((df["target"] * df["penalty"]).sum(), 1e-9)),
        lines=int((qv > 0).sum()),
        baseline_lines=int((base_q > 0).sum()),
        improvement=float(base_obj - obj),
        improvement_pct=float((base_obj - obj) / base_obj) if base_obj > 0 else 0.0,
    )
    return OptimizerResult(
        plan=plan.sort_values("optimised_value", ascending=False),
        status=status, objective=obj, baseline_objective=base_obj,
        spend=float((qv * df["unit_cost"]).sum()), baseline_spend=float((base_q * df["unit_cost"]).sum()),
        space_used=float((qv * df["unit_volume"]).sum()), free_space=free_space,
        unconstrained_spend=float((df["target"] * df["unit_cost"]).sum()), metrics=metrics,
    )
