"""Pure-Python helpers for the dashboard Live Playground.

This module runs live LP, Greedy, and Non-Convex (quartic) supply-chain
solvers with optional What-If stress multipliers and queries the Hive-partitioned
M5 Parquet outputs produced by the PySpark ETL pipeline.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from supply_chain_optimizer.optimization.data import prepare_optimization_data
from supply_chain_optimizer.optimization.greedy_solver import (
    solve_supply_chain_greedy,
)
from supply_chain_optimizer.optimization.lp_solver import solve_supply_chain_lp
from supply_chain_optimizer.optimization.objective import (
    calculate_objective,
    calculate_objective_gradient,
)
from supply_chain_optimizer.optimization.quartic_study import (
    OPTIMALITY_TOLERANCE,
    first_order_optimality_residual,
)
from supply_chain_optimizer.optimization.sparse_solver import (
    solve_supply_chain_sparse,
)


def _compute_utilization_matrix(
    inventory: np.ndarray, warehouse_capacities: np.ndarray
) -> np.ndarray:
    """Return daily warehouse utilization shaped ``(W, T)``."""
    warehouse_inventory = np.asarray(inventory, dtype=float).sum(axis=1)
    return warehouse_inventory / np.asarray(warehouse_capacities, dtype=float)[:, None]


def _summarize_model_solution(
    name: str,
    solution: dict[str, Any],
    data: dict[str, Any],
    *,
    nonconvex_weight: float,
    target_utilization: float,
    runtime_seconds: float,
) -> tuple[dict[str, Any], np.ndarray]:
    """Compute comparable cost, fulfilment, and utilization metrics for one model."""
    components = calculate_objective(
        solution["procurement"],
        solution["shipments"],
        solution["inventory"],
        solution["shortage"],
        data,
        nonconvex_weight=nonconvex_weight,
        target_utilization=target_utilization,
    )
    operating_cost = (
        components["procurement_cost"]
        + components["inbound_transport_cost"]
        + components["outbound_transport_cost"]
        + components["holding_cost"]
        + components["shortage_cost"]
    )
    total_demand = float(np.sum(data["demand"]))
    total_shortage = float(np.sum(solution["shortage"]))
    fulfilment_pct = (
        100.0 * max(0.0, total_demand - total_shortage) / total_demand
        if total_demand > 0.0
        else 100.0
    )

    util = _compute_utilization_matrix(
        solution["inventory"], data["warehouse_capacities"]
    )
    daily_var = np.var(util, axis=0)
    target_dev = np.abs(util - float(target_utilization))

    summary = {
        "Model": name,
        "Operating Cost": operating_cost,
        "Procurement": components["procurement_cost"],
        "Inbound": components["inbound_transport_cost"],
        "Outbound": components["outbound_transport_cost"],
        "Holding": components["holding_cost"],
        "Shortage": components["shortage_cost"],
        "Quartic Regularizer": components["nonconvex_regularizer"],
        "Weighted Regularizer": components["weighted_nonconvex_cost"],
        "Total Objective": components["total_cost"],
        "Fulfilment (%)": fulfilment_pct,
        "Total Shortage": total_shortage,
        "Mean Utilization": float(np.mean(util)),
        "Target MAE": float(np.mean(target_dev)),
        "Cross-WH Variance": float(np.mean(daily_var)),
        "Runtime (s)": runtime_seconds,
    }
    return summary, util


def run_live_optimization(
    project_root: str | Path,
    *,
    demand_scenario: str = "expected",
    horizon_days: int = 8,
    nonconvex_weight: float = 1000.0,
    target_utilization: float = 0.45,
    initialization: str = "lp_warm_start",
    demand_scale: float = 1.0,
    capacity_scale: float = 1.0,
    shortage_scale: float = 1.0,
    max_iterations: int = 500,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Run LP, Greedy, and NCO solvers live with optional What-If scaling."""
    if demand_scale <= 0 or capacity_scale <= 0 or shortage_scale <= 0:
        raise ValueError("What-If scale factors must all be strictly positive.")
    if not (0.0 < target_utilization <= 1.0):
        raise ValueError("target_utilization must be in (0, 1].")
    if initialization not in {"lp_warm_start", "greedy_feasible"}:
        raise ValueError(
            "initialization must be 'lp_warm_start' or 'greedy_feasible'"
        )

    data = prepare_optimization_data(
        project_root,
        horizon_days=int(horizon_days),
        demand_scenario=demand_scenario,
    )
    data["demand"] = data["demand"] * float(demand_scale)
    data["warehouse_capacities"] = data["warehouse_capacities"] * float(
        capacity_scale
    )
    data["shortage_penalty"] = data["shortage_penalty"] * float(shortage_scale)

    t0 = time.perf_counter()
    lp_result = solve_supply_chain_lp(data)
    lp_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    greedy_result = solve_supply_chain_greedy(data)
    greedy_time = time.perf_counter() - t0

    init_sol = (
        lp_result if initialization == "lp_warm_start" else greedy_result
    )
    t0 = time.perf_counter()
    nco_result = solve_supply_chain_sparse(
        data,
        nonconvex_weight=float(nonconvex_weight),
        target_utilization=float(target_utilization),
        max_iterations=int(max_iterations),
        tolerance=float(tolerance),
        initial_solution=init_sol,
    )
    nco_time = time.perf_counter() - t0

    kkt_residual = first_order_optimality_residual(
        nco_result,
        data,
        calculate_objective_gradient,
        gradient_kwargs={
            "nonconvex_weight": float(nonconvex_weight),
            "target_utilization": float(target_utilization),
        },
    )

    lp_summary, lp_util = _summarize_model_solution(
        "Linear Programming",
        lp_result,
        data,
        nonconvex_weight=0.0,
        target_utilization=target_utilization,
        runtime_seconds=lp_time,
    )
    nco_summary, nco_util = _summarize_model_solution(
        "Non-Convex (Quartic)",
        nco_result,
        data,
        nonconvex_weight=nonconvex_weight,
        target_utilization=target_utilization,
        runtime_seconds=nco_time,
    )
    greedy_summary, greedy_util = _summarize_model_solution(
        "Greedy Heuristic",
        greedy_result,
        data,
        nonconvex_weight=0.0,
        target_utilization=target_utilization,
        runtime_seconds=greedy_time,
    )

    comparison_df = pd.DataFrame([lp_summary, nco_summary, greedy_summary])

    cost_rows = []
    for row in (lp_summary, nco_summary, greedy_summary):
        for comp in ("Procurement", "Inbound", "Outbound", "Holding", "Shortage"):
            cost_rows.append(
                {
                    "Model": row["Model"],
                    "Component": comp,
                    "Cost": row[comp],
                }
            )
    cost_breakdown_df = pd.DataFrame(cost_rows)

    util_rows = []
    dates = data["dates"]
    warehouses = data["warehouses"]
    for model_label, util_arr in (
        ("Linear Programming", lp_util),
        ("Non-Convex (Quartic)", nco_util),
        ("Greedy Heuristic", greedy_util),
    ):
        for w_idx, warehouse_id in enumerate(warehouses):
            for t_idx, date_str in enumerate(dates):
                util_rows.append(
                    {
                        "Model": model_label,
                        "Warehouse": warehouse_id,
                        "Day": t_idx + 1,
                        "Date": date_str,
                        "Utilization": float(util_arr[w_idx, t_idx]),
                    }
                )
    utilization_df = pd.DataFrame(util_rows)

    opt_res = nco_result["result"]
    converged = bool(opt_res.success) and kkt_residual <= OPTIMALITY_TOLERANCE

    return {
        "comparison_df": comparison_df,
        "cost_breakdown_df": cost_breakdown_df,
        "utilization_df": utilization_df,
        "diagnostics": {
            "solver_success": bool(opt_res.success),
            "solver_message": str(opt_res.message),
            "iterations": int(opt_res.nit),
            "feasible": bool(nco_result["feasible"]),
            "converged": converged,
            "kkt_residual": float(kkt_residual),
            "kkt_threshold": float(OPTIMALITY_TOLERANCE),
            "max_equality_violation": float(nco_result["max_equality_violation"]),
            "max_inequality_violation": float(nco_result["max_inequality_violation"]),
            "minimum_variable": float(nco_result["minimum_variable"]),
            "total_demand": float(np.sum(data["demand"])),
            "free_variables": int(nco_result["free_variable_count"]),
        },
    }


def list_m5_parquet_filters(parquet_dir: str | Path) -> dict[str, list[Any]]:
    """Return available partition and filter values from processed M5 Parquet."""
    path = Path(parquet_dir)
    if not path.exists():
        return {"states": [], "years": [], "stores": [], "items": []}

    dataset = ds.dataset(str(path), format="parquet", partitioning="hive")
    table = dataset.to_table(columns=["state_id", "year", "store_id", "item_id"])
    frame = table.to_pandas()
    return {
        "states": sorted(frame["state_id"].dropna().unique().tolist()),
        "years": sorted(int(y) for y in frame["year"].dropna().unique().tolist()),
        "stores": sorted(frame["store_id"].dropna().unique().tolist()),
        "items": sorted(frame["item_id"].dropna().unique().tolist()),
    }


def query_processed_m5_parquet(
    parquet_dir: str | Path,
    *,
    states: list[str] | None = None,
    years: list[int] | None = None,
    stores: list[str] | None = None,
    items: list[str] | None = None,
    preview_limit: int = 100,
) -> dict[str, Any]:
    """Query Hive-partitioned M5 Parquet files with pushdown filters."""
    path = Path(parquet_dir)
    if not path.exists():
        raise FileNotFoundError(f"Processed Parquet directory not found: {path}")

    t0 = time.perf_counter()
    dataset = ds.dataset(str(path), format="parquet", partitioning="hive")

    filter_expr = None
    for col, values in (
        ("state_id", states),
        ("year", years),
        ("store_id", stores),
        ("item_id", items),
    ):
        if values:
            clause = ds.field(col).isin(values)
            filter_expr = clause if filter_expr is None else (filter_expr & clause)

    columns = [
        "date",
        "year",
        "state_id",
        "store_id",
        "item_id",
        "cat_id",
        "sales_qty",
        "sell_price",
        "event_name_1",
        "snap_CA",
        "snap_TX",
        "snap_WI",
    ]
    scanner = dataset.scanner(columns=columns, filter=filter_expr)
    df = scanner.to_table().to_pandas()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if not df.empty:
        df["revenue"] = df["sales_qty"].astype(float) * df["sell_price"].astype(float)
        by_store_item = (
            df.groupby(["state_id", "store_id", "item_id"], as_index=False)
            .agg(
                records=("sales_qty", "count"),
                total_units=("sales_qty", "sum"),
                avg_daily_units=("sales_qty", "mean"),
                avg_price=("sell_price", "mean"),
                total_revenue=("revenue", "sum"),
            )
            .sort_values("total_units", ascending=False)
        )
        monthly_trend = (
            df.assign(year_month=pd.to_datetime(df["date"]).dt.to_period("M").astype(str))
            .groupby(["year_month", "state_id"], as_index=False)
            .agg(total_units=("sales_qty", "sum"))
            .sort_values("year_month")
        )
        preview = df.sort_values(["date", "store_id", "item_id"], ascending=[False, True, True]).head(
            int(preview_limit)
        )
    else:
        by_store_item = pd.DataFrame()
        monthly_trend = pd.DataFrame()
        preview = df

    return {
        "elapsed_ms": elapsed_ms,
        "row_count": int(len(df)),
        "total_units": int(df["sales_qty"].sum()) if not df.empty else 0,
        "total_revenue": float(df["revenue"].sum()) if not df.empty else 0.0,
        "by_store_item": by_store_item,
        "monthly_trend": monthly_trend,
        "preview": preview,
    }
