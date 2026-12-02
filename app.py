from pathlib import Path
import json
import sys

import pandas as pd
import streamlit as st
import altair as alt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(ROOT / "src"))

from supply_chain_optimizer.live_playground import (  # noqa: E402
    list_m5_parquet_filters,
    query_processed_m5_parquet,
    run_live_optimization,
)
from supply_chain_optimizer.optimization.quartic_study import (  # noqa: E402
    INITIALIZATION_LABELS,
    available_weights,
    filter_quartic_runs,
    load_quartic_study,
)

FORECAST_DIR = ROOT / "artifacts" / "forecasting"
SIMULATION_DIR = ROOT / "artifacts" / "simulation"
OPTIMIZATION_DIR = ROOT / "artifacts" / "optimization" / "8_day_sparse"
QUARTIC_STUDY_DIR = ROOT / "artifacts" / "quartic_study"
M5_PARQUET_DIR = (
    ROOT / "data" / "subsets" / "m5_small" / "processed" / "sales_enriched"
)
M5_ETL_REPORT = (
    ROOT / "data" / "subsets" / "m5_small" / "reports" / "m5_etl_report.json"
)

TABLE_DIR = ROOT / "reports" / "final_results" / "tables"
FIGURE_DIR = ROOT / "reports" / "final_results" / "figures"

FORECAST_REPORT = (
    ROOT / "reports" / "forecasting" / "final_forecasting_report.json"
)
OPTIMIZATION_REPORT = OPTIMIZATION_DIR / "optimization_report.json"
BASELINE_REPORT = TABLE_DIR / "baseline_simulation_summary.json"

st.set_page_config(
    page_title="Multi-Warehouse Supply Chain Optimizer",
    page_icon="📦",
    layout="wide",
)


# ============================================================
# DATA LOADING FUNCTIONS
# ============================================================

@st.cache_data
def load_json(path):
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            st.warning(f"Could not read {path.name}: {e}")
    return None


@st.cache_data
def load_csv(path):
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception as e:
            st.warning(f"Could not read {path.name}: {e}")
    return None


def load_first_available(*paths):
    for path in paths:
        if path.exists():
            return load_csv(path)
    return None


def show_missing(filename):
    st.warning(f"Saved result not found: {filename}")


def show_metric(label, value, help_text=None):
    st.metric(label, value, help=help_text)


def as_flag(value):
    """Convert a CSV flag that may contain NaN into a bool."""

    return bool(value) if pd.notna(value) else False


# ============================================================
# LOAD SAVED EXPERIMENT RESULTS
# ============================================================

forecast_report = load_json(FORECAST_REPORT)
optimization_report = load_json(OPTIMIZATION_REPORT)
baseline_report = load_json(BASELINE_REPORT)

# Forecasting artifacts
forecasts = load_first_available(
    FORECAST_DIR / "future_demand_forecasts.csv",
    FORECAST_DIR / "future_forecasts.csv",
)

forecast_metrics = load_first_available(
    FORECAST_DIR / "validation_metrics.csv",
    TABLE_DIR / "forecasting_model_comparison.csv",
)

feature_importance = load_first_available(
    FORECAST_DIR / "final_feature_importance.csv",
    FORECAST_DIR / "feature_importance.csv",
)

# Simulation artifacts
baseline_daily = load_csv(
    SIMULATION_DIR / "baseline_daily_metrics.csv"
)

# Optimization and evaluation tables
lp_comparison = load_csv(
    TABLE_DIR / "lp_vs_nonconvex_comparison.csv"
)

# IMPORTANT: Use the same variable name throughout the app.
sensitivity = load_csv(
    TABLE_DIR / "regularization_sensitivity.csv"
)

utilization = load_csv(
    TABLE_DIR / "warehouse_utilization_comparison.csv"
)

model_comparison = load_csv(
    TABLE_DIR / "forecasting_model_comparison.csv"
)

try:
    quartic_study_data = load_quartic_study(QUARTIC_STUDY_DIR)
except Exception as error:  # noqa: BLE001
    quartic_study_data = {
        "all_runs": None,
        "summary": None,
        "solver_diagnostics": None,
        "three_model_comparison": None,
        "metadata": None,
    }
    st.warning(f"Could not load the quartic study artifacts: {error}")


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("📦 Supply Chain Optimizer")
st.sidebar.caption("Research Project Dashboard")

page = st.sidebar.radio(
    "Navigate",
    [
        "Project Overview",
        "Live Playground",
        "Demand Forecasting",
        "Supply Chain Simulation",
        "Optimization Results",
        "Sensitivity Analysis",
        "Quartic Study",
    ],
)

st.sidebar.divider()
st.sidebar.caption("Decision-Aware Non-Convex Optimization")
st.sidebar.caption("M5 Dataset | PySpark | LightGBM | SciPy")

st.sidebar.divider()
st.sidebar.caption(
    "Live Playground runs solvers and Parquet queries on demand."
)
st.sidebar.caption(
    "Other pages display saved 28-day and 36-run study artifacts."
)


# ============================================================
# 1. PROJECT OVERVIEW
# ============================================================

if page == "Project Overview":

    st.title("📦 Multi-Warehouse Supply Chain Optimizer")

    st.markdown(
        """
        **Decision-Aware Non-Convex Optimization for Multi-Warehouse
        Supply Chain Management Under Demand and Supply Uncertainty**

        This project combines big data processing, demand forecasting,
        uncertainty modeling, supply-chain simulation, and constrained
        non-convex optimization.
        """
    )

    st.divider()

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        show_metric("Stores", "4")

    with c2:
        show_metric("Products", "8")

    with c3:
        show_metric("Warehouses", "3")

    with c4:
        show_metric("Forecast horizon", "28 days")

    st.divider()

    st.subheader("Project Pipeline")

    st.markdown(
        """
        1. **Data Processing:** M5 retail data processed using PySpark.
        2. **Demand Forecasting:** LightGBM predicts future demand.
        3. **Uncertainty Modeling:** Empirical validation residuals
           generate low, expected, and high demand scenarios.
        4. **Supply Chain Simulation:** A synthetic multi-warehouse
           network evaluates baseline operations.
        5. **Optimization:** LP and non-convex models determine
           procurement, shipments, inventory, and shortages.
        6. **Evaluation:** Operating costs, warehouse utilization,
           constraints, and regularization sensitivity are compared.
        """
    )

    st.info(
        "The M5 dataset provides retail sales, calendar, and price information. "
        "Supplier, warehouse, inventory, and logistics parameters are "
        "synthetic assumptions used to construct the supply-chain network."
    )

    st.subheader("Research Components")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Big Data Analytics")
        st.markdown(
            """
            - PySpark-based data processing
            - Feature engineering
            - LightGBM demand forecasting
            - Empirical demand scenarios
            """
        )

    with col2:
        st.markdown("### Non-Convex Optimization")
        st.markdown(
            """
            - Multi-period inventory decisions
            - Supplier and warehouse constraints
            - Non-convex utilization regularization
            - Linear programming baseline comparison
            """
        )


# ============================================================
# 2. DEMAND FORECASTING
# ============================================================

elif page == "Demand Forecasting":

    st.title("📈 Demand Forecasting")

    if forecast_report:

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            show_metric(
                "Model",
                forecast_report.get("model", "N/A"),
            )

        with c2:
            show_metric(
                "Training days",
                forecast_report.get("training_days", "N/A"),
            )

        with c3:
            show_metric(
                "Forecast horizon",
                f'{forecast_report.get("forecast_horizon_days", "N/A")} days',
            )

        with c4:
            show_metric(
                "Forecast records",
                forecast_report.get("forecast_rows", "N/A"),
            )

        st.divider()

        # Forecast dataset
        st.subheader("Forecast Dataset")

        if forecasts is not None:

            st.write(f"Total records: {len(forecasts):,}")

            st.dataframe(
                forecasts.head(20),
                use_container_width=True,
            )

            required_columns = {
                "date",
                "demand_low",
                "demand_expected",
                "demand_high",
            }

            if required_columns.issubset(forecasts.columns):

                daily = forecasts.copy()
                daily["date"] = pd.to_datetime(daily["date"])

                daily = (
                    daily.groupby("date")[
                        [
                            "demand_low",
                            "demand_expected",
                            "demand_high",
                        ]
                    ]
                    .sum()
                    .sort_index()
                )

                st.subheader("Daily Demand Scenarios")
                st.line_chart(daily)

                st.caption(
                    "Scenarios are generated using empirical validation "
                    "residuals. They are not statistically guaranteed "
                    "prediction intervals."
                )

        else:
            show_missing(
                "artifacts/forecasting/future_demand_forecasts.csv"
            )

        # Forecast validation
        st.divider()
        st.subheader("Forecast Validation")

        validation_data = (
            model_comparison
            if model_comparison is not None
            else forecast_metrics
        )

        if validation_data is not None:
            st.dataframe(
                validation_data,
                use_container_width=True,
            )
        else:
            show_missing("Forecast validation metrics")

        # Feature importance
        st.divider()
        st.subheader("Feature Importance")

        if feature_importance is not None:

            st.dataframe(
                feature_importance,
                use_container_width=True,
            )

            if {"feature", "importance"}.issubset(
                feature_importance.columns
            ):

                importance_chart = (
                    feature_importance
                    .sort_values("importance", ascending=False)
                    .set_index("feature")[["importance"]]
                )

                st.bar_chart(importance_chart)

        else:
            show_missing("Feature importance CSV")

    else:
        show_missing(
            "reports/forecasting/final_forecasting_report.json"
        )


# ============================================================
# 3. BASELINE SUPPLY CHAIN SIMULATION
# ============================================================

elif page == "Supply Chain Simulation":

    st.title("🏭 Baseline Supply Chain Simulation")

    if baseline_report:

        total_demand = baseline_report.get("total_demand", 0)
        fulfilled = baseline_report.get("total_fulfilled", 0)
        shortage = baseline_report.get("total_shortage", 0)

        fulfilment_rate = baseline_report.get(
            "overall_fulfilment_rate", 0
        )

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            show_metric("Total demand", f"{total_demand:,.2f}")

        with c2:
            show_metric("Fulfilled demand", f"{fulfilled:,.2f}")

        with c3:
            show_metric("Unmet demand", f"{shortage:,.2f}")

        with c4:
            show_metric("Fulfilment rate", f"{fulfilment_rate:.2%}")

        st.divider()

        # Operating cost breakdown
        st.subheader("Operating Cost Breakdown")

        cost_data = pd.DataFrame(
            {
                "Cost Component": [
                    "Procurement",
                    "Inbound Transport",
                    "Outbound Transport",
                    "Holding",
                    "Shortage",
                ],
                "Cost": [
                    baseline_report.get("total_procurement_cost", 0),
                    baseline_report.get("total_inbound_transport_cost", 0),
                    baseline_report.get("total_outbound_transport_cost", 0),
                    baseline_report.get("total_holding_cost", 0),
                    baseline_report.get("total_shortage_cost", 0),
                ],
            }
        )

        st.bar_chart(
            cost_data.set_index("Cost Component")
        )

        st.dataframe(
            cost_data,
            use_container_width=True,
        )

    else:
        show_missing("baseline_simulation_summary.json")

    # Daily simulation results
    st.divider()
    st.subheader("Daily Simulation Metrics")

    if baseline_daily is not None:

        st.dataframe(
            baseline_daily,
            use_container_width=True,
        )

        daily = baseline_daily.copy()

        if "date" in daily.columns:
            daily["date"] = pd.to_datetime(daily["date"])
            daily = daily.set_index("date")

        demand_columns = [
            col
            for col in [
                "demand",
                "fulfilled_demand",
                "shortage",
            ]
            if col in daily.columns
        ]

        if demand_columns:
            st.subheader("Daily Demand vs Fulfilled Demand")
            st.line_chart(daily[demand_columns])

        if "ending_inventory" in daily.columns:
            st.subheader("Daily Ending Inventory")
            st.line_chart(daily[["ending_inventory"]])

        if "fulfilment_rate" in daily.columns:
            st.subheader("Daily Fulfilment Rate")
            st.line_chart(daily[["fulfilment_rate"]])

    else:
        show_missing(
            "artifacts/simulation/baseline_daily_metrics.csv"
        )


# ============================================================
# 4. LP VS NON-CONVEX OPTIMIZATION
# ============================================================

elif page == "Optimization Results":

    st.title("⚙️ LP vs Non-Convex Optimization")

    if optimization_report:

        st.subheader("Solver Information")

        c1, c2, c3 = st.columns(3)

        with c1:
            show_metric(
                "Solver",
                optimization_report.get("solver", "N/A"),
            )

        with c2:
            show_metric(
                "Iterations",
                optimization_report.get("iterations", "N/A"),
            )

        with c3:
            runtime = optimization_report.get(
                "execution_time_seconds", 0
            )
            show_metric("Runtime", f"{runtime:.2f} sec")

        validation = optimization_report.get("validation", {})
        validation_passed = validation.get("overall_pass", False)

        if optimization_report.get("success") and validation_passed:
            st.success(
                "Solver completed successfully. All reported "
                "constraint validation checks passed."
            )
        else:
            st.warning(
                "Solver success or constraint validation needs attention."
            )

        # Objective components
        st.divider()
        st.subheader("Objective Components")

        components = optimization_report.get(
            "objective_components", {}
        )

        if components:

            component_df = pd.DataFrame(
                {
                    "Component": list(components.keys()),
                    "Value": list(components.values()),
                }
            )

            st.dataframe(
                component_df,
                use_container_width=True,
            )

        # LP comparison
        st.divider()
        st.subheader("LP vs Non-Convex Comparison")

        if lp_comparison is not None:
            st.dataframe(
                lp_comparison,
                use_container_width=True,
            )
        else:
            show_missing("lp_vs_nonconvex_comparison.csv")

        # Warehouse utilization
        st.divider()
        st.subheader("Warehouse Utilization Comparison")

        if utilization is not None:

            st.dataframe(
                utilization,
                use_container_width=True,
            )

            if {
                "Warehouse",
                "LP_mean_utilization",
                "NonConvex_mean_utilization",
            }.issubset(utilization.columns):

                chart_data = utilization.set_index("Warehouse")[
                    [
                        "LP_mean_utilization",
                        "NonConvex_mean_utilization",
                    ]
                ]

                st.bar_chart(chart_data)

        # Constraint validation
        st.divider()
        st.subheader("Constraint Validation")

        checks = validation.get("checks", {})

        if checks:
            for name, passed in checks.items():

                label = name.replace("_", " ").title()

                if passed:
                    st.success(f"{label}: Passed")
                else:
                    st.error(f"{label}: Failed")

        max_error = validation.get(
            "max_inventory_balance_error",
            "N/A",
        )

        st.write(
            "Maximum inventory balance error:",
            max_error,
        )

        st.caption(
            "The reported optimization uses an 8-day horizon. "
            "The baseline simulation uses a 28-day horizon; their "
            "total costs should not be compared directly."
        )

    else:
        show_missing(
            "artifacts/optimization/8_day_sparse/optimization_report.json"
        )


# ============================================================
# 5. REGULARIZATION SENSITIVITY ANALYSIS
# ============================================================

elif page == "Sensitivity Analysis":

    st.title("📊 Regularization Sensitivity Analysis")

    st.markdown(
        """
        The non-convex regularizer encourages warehouse utilization
        toward a target utilization level. This section compares the
        effect of different regularization weights.
        """
    )

    # Use the correctly loaded variable: sensitivity
    if sensitivity is not None:

        sensitivity_data = sensitivity.copy()

        # Normalize column names
        sensitivity_data.columns = [
            str(col).strip().lower()
            for col in sensitivity_data.columns
        ]

        required_columns = {
            "regularization_weight",
            "operating_cost",
            "regularization_cost",
            "mean_distance_from_target",
        }

        if required_columns.issubset(sensitivity_data.columns):

            sensitivity_data = sensitivity_data.sort_values(
                "regularization_weight"
            )

            st.subheader("Sensitivity Results")

            st.dataframe(
                sensitivity_data,
                use_container_width=True,
            )

            st.caption(
                "The tested regularization weights are 0.1, 1, 10, and 100."
            )

            # Shared logarithmic X-axis
            x_axis = alt.X(
                "regularization_weight:Q",
                title="Regularization Weight (log scale)",
                scale=alt.Scale(
                    type="log",
                    domain=[0.1, 100],
                ),
                axis=alt.Axis(
                    values=[0.1, 1, 10, 100],
                    format="g",
                ),
            )

            # Operating cost chart
            st.divider()
            st.subheader("Operating Cost vs Regularization Weight")

            operating_chart = (
                alt.Chart(sensitivity_data)
                .mark_line(point=True)
                .encode(
                    x=x_axis,
                    y=alt.Y(
                        "operating_cost:Q",
                        title="Operating Cost",
                        scale=alt.Scale(zero=False),
                    ),
                    tooltip=[
                        "regularization_weight",
                        "operating_cost",
                    ],
                )
                .properties(height=320)
            )

            st.altair_chart(
                operating_chart,
                use_container_width=True,
            )

            # Regularization cost chart
            st.divider()
            st.subheader("Regularization Cost vs Weight")

            regularization_chart = (
                alt.Chart(sensitivity_data)
                .mark_line(point=True)
                .encode(
                    x=x_axis,
                    y=alt.Y(
                        "regularization_cost:Q",
                        title="Regularization Cost",
                    ),
                    tooltip=[
                        "regularization_weight",
                        "regularization_cost",
                    ],
                )
                .properties(height=320)
            )

            st.altair_chart(
                regularization_chart,
                use_container_width=True,
            )

            # Distance from target utilization chart
            st.divider()
            st.subheader("Distance from Target Utilization")

            distance_chart = (
                alt.Chart(sensitivity_data)
                .mark_line(point=True)
                .encode(
                    x=x_axis,
                    y=alt.Y(
                        "mean_distance_from_target:Q",
                        title="Mean Distance from Target",
                    ),
                    tooltip=[
                        "regularization_weight",
                        "mean_distance_from_target",
                    ],
                )
                .properties(height=320)
            )

            st.altair_chart(
                distance_chart,
                use_container_width=True,
            )

        else:
            st.error(
                "The sensitivity CSV is missing one or more required columns."
            )

            st.write(
                "Available columns:",
                sensitivity_data.columns.tolist(),
            )

    else:
        show_missing("regularization_sensitivity.csv")


# ============================================================
# 6. QUARTIC STUDY
# ============================================================

elif page == "Quartic Study":

    st.title("🎯 Quartic Study")

    st.markdown(
        """
        The quartic model penalizes deviations from the 45% warehouse
        utilization target:

        \[
        R(u)=(u^2-0.45^2)^2
        \]

        It is a genuinely non-convex objective because
        \(R''(u)=12u^2-4(0.45)^2\) is negative for
        \(0 \\leq u < 0.45/\\sqrt{3} \\approx 0.2598\).
        Every reported solution is a local trust-constr solution, not a
        global optimum.
        """
    )

    all_runs = quartic_study_data["all_runs"]
    summary = quartic_study_data["summary"]
    comparison = quartic_study_data["three_model_comparison"]
    metadata = quartic_study_data["metadata"]

    if all_runs is None:
        show_missing(
            "artifacts/quartic_study/quartic_all_runs.csv"
        )
        st.info(
            "Run `python experiments/quartic_study/"
            "run_quartic_study.py` to generate the quartic study outputs."
        )
    else:
        scenario = st.selectbox(
            "Demand scenario",
            options=["low", "expected", "high"],
            format_func=lambda value: value.capitalize(),
            key="quartic_scenario",
        )

        weights = available_weights(all_runs, scenario)

        if not weights:
            st.error(
                "No quartic weights were found for this scenario."
            )
        else:
            weight = st.selectbox(
                "Quartic penalty weight",
                options=weights,
                format_func=lambda value: f"{value:g}",
                key="quartic_weight",
            )

            initialization_options = ["Best accepted"] + [
                INITIALIZATION_LABELS[name]
                for name in INITIALIZATION_LABELS
            ]

            initialization_choice = st.selectbox(
                "Initialization method",
                options=initialization_options,
                key="quartic_initialization",
            )

            filtered = filter_quartic_runs(
                all_runs,
                scenario=scenario,
                weight=weight,
            )

            selected = None

            if initialization_choice == "Best accepted":
                accepted = filtered[
                    filtered["accepted"].fillna(False).astype(bool)
                ]
                feasible = filtered[
                    filtered["feasible"].fillna(False).astype(bool)
                ]

                if len(accepted):
                    pool = accepted
                elif len(feasible):
                    pool = feasible
                else:
                    pool = filtered

                if len(pool):
                    selected = pool.sort_values(
                        "total_objective", na_position="last"
                    ).iloc[0]
            else:
                label_to_key = {
                    label: key
                    for key, label in INITIALIZATION_LABELS.items()
                }
                initialization_key = label_to_key[
                    initialization_choice
                ]
                subset = filtered[
                    filtered["initialization"] == initialization_key
                ]

                if len(subset):
                    selected = subset.iloc[0]
                else:
                    st.warning(
                        "No run exists for this initialization at the "
                        "selected weight."
                    )

            if selected is not None:
                feasible_flag = as_flag(selected["feasible"])
                converged_flag = as_flag(selected["converged"])
                accepted_flag = as_flag(selected["accepted"])

                c1, c2, c3, c4 = st.columns(4)

                with c1:
                    show_metric(
                        "Operating cost",
                        f"{selected['operating_cost']:,.2f}",
                        "Regularizer excluded.",
                    )

                with c2:
                    show_metric(
                        "Fulfilment rate",
                        f"{selected['fulfilment_rate_percent']:.4f}%",
                    )

                with c3:
                    show_metric(
                        "Mean utilization",
                        f"{selected['mean_warehouse_utilization']:.4f}",
                    )

                with c4:
                    show_metric(
                        "Cross-warehouse variance",
                        f"{selected['mean_cross_warehouse_variance']:.3e}",
                    )

                c5, c6, c7, c8 = st.columns(4)

                with c5:
                    show_metric(
                        "Target deviation (MAE)",
                        f"{selected['utilization_target_mae']:.4f}",
                        "Mean absolute deviation from 0.45.",
                    )

                with c6:
                    show_metric(
                        "Max target deviation",
                        f"{selected['max_target_deviation']:.4f}",
                    )

                with c7:
                    show_metric(
                        "First-order residual",
                        f"{selected['first_order_optimality_residual']:.3e}",
                        "Independent KKT stationarity residual.",
                    )

                with c8:
                    show_metric(
                        "Runtime",
                        f"{selected['runtime_seconds']:.2f} s",
                    )

                if feasible_flag and converged_flag:
                    st.success(
                        "Feasible and converged: all constraint checks "
                        "pass and the independent first-order residual is "
                        "within the documented tolerance."
                    )
                elif feasible_flag:
                    st.warning(
                        "Feasible but not converged: the solution satisfies "
                        "the model constraints, but the independent "
                        "first-order residual exceeds the threshold. "
                        "Feasible does not imply converged."
                    )
                else:
                    st.error(
                        "Not feasible: one or more constraint checks failed. "
                        "This run is preserved in the diagnostics."
                    )

                details = pd.DataFrame(
                    {
                        "Field": [
                            "Scenario",
                            "Quartic weight",
                            "Initialization",
                            "Solver success",
                            "Solver termination",
                            "Iterations",
                            "Solver-reported optimality",
                            "Independent first-order residual",
                            "Optimality threshold",
                            "Feasible",
                            "Converged",
                            "Accepted",
                            "Notes",
                        ],
                        "Value": [
                            selected["scenario"],
                            f"{selected['quartic_weight']:g}",
                            selected["initialization_label"],
                            as_flag(selected["solver_success"]),
                            selected["solver_status"],
                            selected["iterations"],
                            selected["solver_optimality"],
                            selected[
                                "first_order_optimality_residual"
                            ],
                            selected["optimality_threshold"],
                            feasible_flag,
                            converged_flag,
                            accepted_flag,
                            selected["notes"],
                        ],
                    }
                )

                st.subheader("Run diagnostics")
                st.dataframe(
                    details,
                    use_container_width=True,
                )

                if comparison is not None:
                    st.subheader(
                        "Comparison with LP and convex variance"
                    )

                    base_rows = comparison[
                        (comparison["scenario"] == scenario)
                        & (
                            comparison["model"].isin(
                                ["LP", "Variance"]
                            )
                        )
                    ]
                    quartic_rows = comparison[
                        (comparison["scenario"] == scenario)
                        & (comparison["model"] == "Quartic")
                        & (
                            comparison["quartic_weight"].astype(float)
                            == float(weight)
                        )
                    ]

                    st.dataframe(
                        pd.concat(
                            [base_rows, quartic_rows],
                            ignore_index=True,
                        ),
                        use_container_width=True,
                    )

                if summary is not None:
                    st.subheader("Weight sweep summary")
                    st.dataframe(
                        summary[summary["scenario"] == scenario],
                        use_container_width=True,
                    )

                st.subheader("Weight sensitivity")
                metric_labels = {
                    "operating_cost": "Operating cost",
                    "utilization_target_mae": (
                        "Mean absolute deviation from 0.45"
                    ),
                    "mean_cross_warehouse_variance": (
                        "Mean cross-warehouse variance"
                    ),
                }

                metric_choice = st.selectbox(
                    "Chart metric",
                    options=list(metric_labels.values()),
                    key="quartic_metric",
                )
                metric_column = next(
                    column
                    for column, label in metric_labels.items()
                    if label == metric_choice
                )

                scenario_runs = all_runs[
                    all_runs["scenario"] == scenario
                ].copy()
                chart_data = scenario_runs[
                    [
                        "quartic_weight",
                        "initialization_label",
                        metric_column,
                    ]
                ].rename(columns={metric_column: "value"})
                chart_data = chart_data.dropna(subset=["value"])

                chart = (
                    alt.Chart(chart_data)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X(
                            "quartic_weight:Q",
                            title="Quartic weight (log scale)",
                            scale=alt.Scale(type="log"),
                        ),
                        y=alt.Y("value:Q", title=metric_choice),
                        color=alt.Color(
                            "initialization_label:N",
                            title="Initialization",
                        ),
                        tooltip=[
                            alt.Tooltip(
                                "quartic_weight:Q", title="Weight"
                            ),
                            alt.Tooltip(
                                "initialization_label:N",
                                title="Initialization",
                            ),
                            alt.Tooltip(
                                "value:Q", title=metric_choice
                            ),
                        ],
                    )
                    .properties(height=360)
                )

                st.altair_chart(
                    chart,
                    use_container_width=True,
                )

        if metadata:
            st.divider()
            st.caption(
                f"Solver: {metadata.get('solver', 'N/A')} | "
                f"gtol/xtol: {metadata.get('solver_gtol', 'N/A')} | "
                f"optimality threshold: "
                f"{metadata.get('optimality_tolerance', 'N/A')} | "
                f"feasibility tolerance: "
                f"{metadata.get('feasibility_tolerance', 'N/A')}"
            )
            st.caption(
                "Weight grid: "
                + ", ".join(
                    f"{value:g}"
                    for value in metadata.get("weight_grid", [])
                )
            )
            st.caption(
                metadata.get("weight_grid_rationale", "")
            )


# ============================================================
# 7. LIVE PLAYGROUND
# ============================================================

elif page == "Live Playground":

    st.title("⚡ Live Playground")
    st.markdown(
        "Run the **HiGHS LP**, **Greedy Heuristic**, and **SciPy trust-constr "
        "Non-Convex Quartic** solvers live with custom parameters and What-If "
        "stress tests, or query the PySpark-generated **Hive-partitioned M5 "
        "Parquet** dataset."
    )

    tab_opt, tab_bda = st.tabs(
        [
            "⚡ Live Optimization & What-If",
            "🗄️ Live M5 Parquet Explorer (BDA)",
        ]
    )

    with tab_opt:
        with st.form("live_optimization_form"):
            col_a, col_b, col_c = st.columns(3)

            with col_a:
                live_scenario = st.selectbox(
                    "Demand scenario",
                    options=["low", "expected", "high"],
                    index=1,
                )
                live_horizon = st.slider(
                    "Planning horizon (days)",
                    min_value=3,
                    max_value=8,
                    value=8,
                )

            with col_b:
                live_weight = st.select_slider(
                    "Quartic regularizer weight (w)",
                    options=[1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0],
                    value=1000.0,
                    format_func=lambda v: f"{v:,.0f}",
                )
                live_target_util = st.slider(
                    "Target utilization (ρ)",
                    min_value=0.15,
                    max_value=0.85,
                    value=0.45,
                    step=0.05,
                )

            with col_c:
                live_init = st.selectbox(
                    "NCO initialization",
                    options=["lp_warm_start", "greedy_feasible"],
                    format_func=lambda key: INITIALIZATION_LABELS.get(
                        key, key
                    ),
                )
                live_max_iter = st.slider(
                    "Max NCO iterations",
                    min_value=100,
                    max_value=1000,
                    value=500,
                    step=100,
                )

            st.markdown("**What-If Operational Stress Test**")
            s_col1, s_col2, s_col3 = st.columns(3)
            with s_col1:
                demand_scale = st.slider(
                    "Demand multiplier",
                    min_value=0.50,
                    max_value=2.00,
                    value=1.00,
                    step=0.05,
                )
            with s_col2:
                capacity_scale = st.slider(
                    "Warehouse capacity scale",
                    min_value=0.50,
                    max_value=1.50,
                    value=1.00,
                    step=0.05,
                )
            with s_col3:
                shortage_scale = st.slider(
                    "Shortage penalty scale",
                    min_value=0.50,
                    max_value=2.00,
                    value=1.00,
                    step=0.25,
                )

            submitted = st.form_submit_button(
                "🚀 Run Live Optimization",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            with st.spinner(
                "Solving LP (HiGHS), Greedy Heuristic, and Non-Convex Quartic "
                "(trust-constr)..."
            ):
                try:
                    live_output = run_live_optimization(
                        ROOT,
                        demand_scenario=live_scenario,
                        horizon_days=live_horizon,
                        nonconvex_weight=live_weight,
                        target_utilization=live_target_util,
                        initialization=live_init,
                        demand_scale=demand_scale,
                        capacity_scale=capacity_scale,
                        shortage_scale=shortage_scale,
                        max_iterations=live_max_iter,
                    )
                    st.session_state["live_opt_result"] = live_output
                    st.session_state["live_opt_params"] = {
                        "scenario": live_scenario,
                        "horizon": live_horizon,
                        "weight": live_weight,
                        "target_util": live_target_util,
                        "initialization": live_init,
                        "demand_scale": demand_scale,
                        "capacity_scale": capacity_scale,
                        "shortage_scale": shortage_scale,
                    }
                except Exception as exc:  # noqa: BLE001
                    st.error(
                        f"Live solve failed for this configuration: {exc}"
                    )

        if "live_opt_result" in st.session_state:
            live_res = st.session_state["live_opt_result"]
            params = st.session_state["live_opt_params"]
            comp_df = live_res["comparison_df"]
            diag = live_res["diagnostics"]

            lp_row = comp_df[comp_df["Model"] == "Linear Programming"].iloc[0]
            nco_row = comp_df[comp_df["Model"] == "Non-Convex (Quartic)"].iloc[0]
            greedy_row = comp_df[comp_df["Model"] == "Greedy Heuristic"].iloc[0]

            st.caption(
                f"Active live run: scenario={params['scenario']}, "
                f"horizon={params['horizon']}d, weight={params['weight']:,.0f}, "
                f"ρ={params['target_util']:.2f}, "
                f"demand={params['demand_scale']:.2f}x, "
                f"capacity={params['capacity_scale']:.2f}x, "
                f"shortage_penalty={params['shortage_scale']:.2f}x"
            )

            m1, m2, m3, m4 = st.columns(4)
            with m1:
                show_metric(
                    "LP Operating Cost",
                    f"{lp_row['Operating Cost']:,.2f}",
                    f"Solved in {lp_row['Runtime (s)']:.3f} s",
                )
            with m2:
                show_metric(
                    "NCO Operating Cost",
                    f"{nco_row['Operating Cost']:,.2f}",
                    f"Solved in {nco_row['Runtime (s)']:.2f} s",
                )
            with m3:
                show_metric(
                    "Greedy Operating Cost",
                    f"{greedy_row['Operating Cost']:,.2f}",
                    f"Solved in {greedy_row['Runtime (s)']:.3f} s",
                )
            with m4:
                show_metric(
                    "NCO Fulfilment / Target MAE",
                    f"{nco_row['Fulfilment (%)']:.2f}%",
                    f"Target MAE: {nco_row['Target MAE']:.4f}",
                )

            if diag["feasible"] and diag["converged"]:
                st.success(
                    f"Feasible & Converged in {diag['iterations']} iterations "
                    f"({nco_row['Runtime (s)']:.2f} s) | KKT residual: "
                    f"{diag['kkt_residual']:.2e} <= {diag['kkt_threshold']:.1e}"
                )
            elif diag["feasible"]:
                st.warning(
                    f"Feasible after {diag['iterations']} iterations, but KKT "
                    f"residual {diag['kkt_residual']:.2e} exceeds threshold "
                    f"{diag['kkt_threshold']:.1e} ({diag['solver_message']})."
                )
            else:
                st.error(
                    f"Solution infeasible: eq={diag['max_equality_violation']:.2e}, "
                    f"ineq={diag['max_inequality_violation']:.2e}, "
                    f"min_var={diag['minimum_variable']:.2e}"
                )

            st.subheader("Live Model Comparison")
            st.dataframe(comp_df, use_container_width=True)

            c_left, c_right = st.columns(2)

            with c_left:
                st.subheader("Live Cost Breakdown")
                cost_chart = (
                    alt.Chart(live_res["cost_breakdown_df"])
                    .mark_bar()
                    .encode(
                        x=alt.X("Model:N", title=None),
                        y=alt.Y("Cost:Q", title="Cost"),
                        color=alt.Color("Component:N", title="Cost Component"),
                        tooltip=["Model:N", "Component:N", "Cost:Q"],
                    )
                    .properties(height=360)
                )
                st.altair_chart(cost_chart, use_container_width=True)

            with c_right:
                st.subheader("Warehouse Utilization vs Target ρ")
                util_df = live_res["utilization_df"]
                util_focus = util_df[
                    util_df["Model"].isin(
                        ["Linear Programming", "Non-Convex (Quartic)"]
                    )
                ]
                util_lines = (
                    alt.Chart(util_focus)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("Day:O", title="Planning Day"),
                        y=alt.Y(
                            "Utilization:Q",
                            title="Utilization (Inventory / Capacity)",
                        ),
                        color=alt.Color("Warehouse:N", title="Warehouse"),
                        strokeDash=alt.StrokeDash(
                            "Model:N", title="Model"
                        ),
                        tooltip=[
                            "Model:N",
                            "Warehouse:N",
                            "Date:N",
                            alt.Tooltip("Utilization:Q", format=".4f"),
                        ],
                    )
                    .properties(height=360)
                )
                target_rule = (
                    alt.Chart(
                        pd.DataFrame({"Target": [params["target_util"]]})
                    )
                    .mark_rule(color="red", strokeDash=[6, 4])
                    .encode(y="Target:Q")
                )
                st.altair_chart(
                    util_lines + target_rule, use_container_width=True
                )

            with st.expander("Live Solver & KKT Diagnostics"):
                st.json(diag)
        else:
            st.info(
                "Adjust any scenario, quartic weight, target utilization, or "
                "What-If stress sliders above and click **Run Live Optimization**."
            )

    with tab_bda:
        etl_report = load_json(M5_ETL_REPORT)
        if etl_report is not None:
            st.subheader("PySpark ETL Validation Summary")
            row_counts = etl_report.get("row_counts", {})
            pq_metrics = etl_report.get("parquet_metrics", {})
            e1, e2, e3, e4 = st.columns(4)
            with e1:
                show_metric(
                    "Enriched Sales Rows",
                    f"{row_counts.get('sales_enriched', {}).get('actual', 0):,}",
                )
            with e2:
                show_metric(
                    "Parquet Partitions / Files",
                    str(pq_metrics.get("sales_enriched", {}).get("file_count", "N/A")),
                    "Hive-partitioned by year and state_id (Snappy)",
                )
            with e3:
                corrupt_pass = etl_report.get("corrupt_records", {}).get("pass")
                show_metric(
                    "Corrupt Records Check",
                    "PASS (0)" if corrupt_pass else "FAIL",
                )
            with e4:
                overall = etl_report.get("overall_pass")
                show_metric(
                    "ETL Post-Validation",
                    "PASS" if overall else "FAIL",
                )

        if not M5_PARQUET_DIR.exists():
            st.warning(
                f"Processed Parquet directory not found: {M5_PARQUET_DIR}"
            )
        else:
            @st.cache_data
            def _cached_parquet_filters(path_str: str):
                return list_m5_parquet_filters(path_str)

            filters = _cached_parquet_filters(str(M5_PARQUET_DIR))

            f1, f2, f3, f4 = st.columns(4)
            with f1:
                sel_states = st.multiselect(
                    "Partition: state_id",
                    options=filters["states"],
                    default=filters["states"],
                )
            with f2:
                default_years = filters["years"][-2:] if len(filters["years"]) >= 2 else filters["years"]
                sel_years = st.multiselect(
                    "Partition: year",
                    options=filters["years"],
                    default=default_years,
                )
            with f3:
                sel_stores = st.multiselect(
                    "Store",
                    options=filters["stores"],
                    default=[],
                    placeholder="All stores",
                )
            with f4:
                sel_items = st.multiselect(
                    "Item",
                    options=filters["items"],
                    default=[],
                    placeholder="All items",
                )

            query_result = query_processed_m5_parquet(
                M5_PARQUET_DIR,
                states=sel_states,
                years=sel_years,
                stores=sel_stores,
                items=sel_items,
                preview_limit=100,
            )

            q1, q2, q3, q4 = st.columns(4)
            with q1:
                show_metric("Matched Rows", f"{query_result['row_count']:,}")
            with q2:
                show_metric("Query Time", f"{query_result['elapsed_ms']:.1f} ms")
            with q3:
                show_metric("Total Units Sold", f"{query_result['total_units']:,}")
            with q4:
                show_metric("Total Revenue", f"${query_result['total_revenue']:,.2f}")

            if not query_result["monthly_trend"].empty:
                st.subheader("Monthly Demand Trend (Filtered Parquet Scan)")
                trend_chart = (
                    alt.Chart(query_result["monthly_trend"])
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("year_month:N", title="Year-Month"),
                        y=alt.Y("total_units:Q", title="Total Units Sold"),
                        color=alt.Color("state_id:N", title="State"),
                        tooltip=["year_month:N", "state_id:N", "total_units:Q"],
                    )
                    .properties(height=320)
                )
                st.altair_chart(trend_chart, use_container_width=True)

            if not query_result["by_store_item"].empty:
                st.subheader("Store-Item Aggregation")
                st.dataframe(
                    query_result["by_store_item"], use_container_width=True
                )

            st.subheader("Sample Enriched Parquet Records (Latest 100)")
            st.dataframe(query_result["preview"], use_container_width=True)


# ============================================================
# SAVED EXPERIMENT FIGURES
# ============================================================

if page != "Live Playground":
    st.divider()
    st.subheader("🖼️ Saved Experiment Figures")

    figure_names = [
        "01_demand_fulfilment.png",
        "02_daily_shortage.png",
        "03_baseline_inventory.png",
        "04_baseline_cost_breakdown.png",
        "05_optimized_warehouse_inventory.png",
        "06_lp_vs_nc_utilization.png",
    ]

    existing_figures = [
        name
        for name in figure_names
        if (FIGURE_DIR / name).exists()
    ]

    if existing_figures:

        columns = st.columns(2)

        for index, name in enumerate(existing_figures):

            with columns[index % 2]:

                st.image(
                    str(FIGURE_DIR / name),
                    caption=(
                        name.replace(".png", "")
                        .replace("_", " ")
                        .title()
                    ),
                    use_container_width=True,
                )

    else:
        st.info(
            "No saved experiment figures were found in "
            "reports/final_results/figures."
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Multi-Warehouse Supply Chain Optimizer | "
    "Big Data Analytics + Non-Convex Optimization"
)