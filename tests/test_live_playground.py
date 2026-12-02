"""Tests for the Live Playground optimization and Parquet query helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from supply_chain_optimizer.live_playground import (  # noqa: E402
    list_m5_parquet_filters,
    query_processed_m5_parquet,
    run_live_optimization,
)


def test_run_live_optimization_what_if():
    result = run_live_optimization(
        PROJECT_ROOT,
        demand_scenario="expected",
        horizon_days=4,
        nonconvex_weight=100.0,
        target_utilization=0.45,
        initialization="lp_warm_start",
        demand_scale=1.15,
        capacity_scale=1.0,
        shortage_scale=1.0,
        max_iterations=200,
    )

    comp = result["comparison_df"]
    assert set(comp["Model"]) == {
        "Linear Programming",
        "Non-Convex (Quartic)",
        "Greedy Heuristic",
    }
    assert result["diagnostics"]["feasible"] is True
    assert not result["utilization_df"].empty
    assert not result["cost_breakdown_df"].empty


def test_run_live_optimization_rejects_nonpositive_scale():
    with pytest.raises(ValueError):
        run_live_optimization(PROJECT_ROOT, demand_scale=0.0)


def test_live_parquet_filters_and_query():
    parquet_dir = (
        PROJECT_ROOT
        / "data"
        / "subsets"
        / "m5_small"
        / "processed"
        / "sales_enriched"
    )
    filters = list_m5_parquet_filters(parquet_dir)
    assert "CA" in filters["states"]
    assert len(filters["years"]) >= 1

    query_res = query_processed_m5_parquet(
        parquet_dir,
        states=["CA"],
        years=[filters["years"][0]],
        preview_limit=10,
    )
    assert query_res["row_count"] > 0
    assert len(query_res["preview"]) <= 10
    assert not query_res["by_store_item"].empty
