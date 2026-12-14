from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Delhi Electricity Forecasting",
    page_icon="⚡",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

MASTER_FILE = ROOT / "results/final_consolidation/master_test_comparison.csv"
RARE_FILE = ROOT / "results/final_consolidation/rare_day_comparison.csv"
ADDITIONAL_FILE = ROOT / "results/final_consolidation/additional_test_metrics.csv"
BLEND_FILE = ROOT / "results/blending/test_blended_forecasts.csv"


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_data():
    master = pd.read_csv(MASTER_FILE)
    rare = pd.read_csv(RARE_FILE)
    additional = pd.read_csv(ADDITIONAL_FILE)
    forecasts = pd.read_csv(BLEND_FILE)

    forecasts["forecast_origin"] = forecasts["forecast_origin"].astype(str)
    forecasts["target_timestamp"] = pd.to_datetime(
        forecasts["target_timestamp"]
    )

    return master, rare, additional, forecasts


st.title("⚡ Delhi Electricity Demand Forecasting")
st.caption(
    "Retrieval-Augmented Time-Series Foundation Models for "
    "Electricity Demand Forecasting on Rare Days"
)

required_files = [MASTER_FILE, RARE_FILE, ADDITIONAL_FILE, BLEND_FILE]
missing_files = [str(p.relative_to(ROOT)) for p in required_files if not p.exists()]

if missing_files:
    st.error("Required result files are missing:")
    for filename in missing_files:
        st.write(f"- {filename}")
    st.stop()

master, rare, additional, forecasts = load_data()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

section = st.sidebar.radio(
    "Select section",
    [
        "Project Overview",
        "Model Comparison",
        "Rare-Day Analysis",
        "Forecast Explorer",
        "Methodology & Limitations"
    ]
)


# --------------------------------------------------
# PROJECT OVERVIEW
# --------------------------------------------------

if section == "Project Overview":

    st.header("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Test observations", "8,784")
    col2.metric("Test forecast origins", "366")
    col3.metric("Forecast horizon", "24 hours")
    col4.metric("Historical lookback", "168 hours")

    st.subheader("Best overall test results")

    demand = additional[
        additional["model"] == "Chronos-3 demand-only"
    ]

    blend = additional[
        additional["model"] == "Chronos-3 + Retrieval (90:10)"
    ]

    if not demand.empty:
        row = demand.iloc[0]
        a, b = st.columns(2)
        a.metric("Chronos-3 MAE", f'{row["MAE_MW"]:.2f} MW')
        b.metric("Chronos-3 RMSE", f'{row["RMSE_MW"]:.2f} MW')

    if not blend.empty:
        row = blend.iloc[0]
        a, b = st.columns(2)
        a.metric("Blend MAE", f'{row["MAE_MW"]:.2f} MW')
        b.metric("Blend RMSE", f'{row["RMSE_MW"]:.2f} MW')

    st.subheader("Project pipeline")

    st.markdown("""
    1. **Data collection:** Delhi electricity demand from NITI Aayog ICED.
    2. **Weather integration:** ERA5 weather variables through Open-Meteo.
    3. **Preprocessing:** Hourly time-series preparation and chronological splits.
    4. **Forecasting:** Chronos-3, seasonal naive, KNN, LightGBM and retrieval.
    5. **Retrieval augmentation:** Similar historical windows are used to retrieve
       future demand trajectories.
    6. **Blending:** Chronos and retrieval forecasts are combined using a weight
       selected on the 2023 validation set.
    7. **Evaluation:** Final evaluation on the untouched 2024 test period.
    """)

    st.info(
        "The final test period is 2024. Model selection and blend-weight "
        "selection were performed using validation data from 2023."
    )


# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------

elif section == "Model Comparison":

    st.header("Model Performance Comparison")
    st.caption("All metrics below are calculated on the 2024 test set.")

    st.subheader("Overall model comparison")

    display_master = master.sort_values("mae_mw").copy()

    fig = px.bar(
        display_master,
        x="model",
        y="mae_mw",
        color="model",
        title="Mean Absolute Error (MW)",
        labels={"model": "Model", "mae_mw": "MAE (MW)"}
    )
    fig.update_layout(showlegend=False, xaxis_tickangle=-25)
    st.plotly_chart(fig, use_container_width=True)

    fig = px.bar(
        display_master,
        x="model",
        y="rmse_mw",
        color="model",
        title="Root Mean Squared Error (MW)",
        labels={"model": "Model", "rmse_mw": "RMSE (MW)"}
    )
    fig.update_layout(showlegend=False, xaxis_tickangle=-25)
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        display_master[
            ["model", "observations", "mae_mw", "rmse_mw"]
        ].round(3),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Additional probabilistic metrics")

    st.caption(
        "These metrics use the available q10, q50 and q90 forecasts. "
        "They do not represent evaluation across all nine quantiles."
    )

    st.dataframe(
        additional.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("""
    **Metric interpretation**

    - **MAE:** Average absolute forecasting error.
    - **RMSE:** Penalizes larger forecasting errors more strongly.
    - **MASE:** Error relative to the training-set seasonal-naive scale.
    - **Weighted Quantile Loss:** Evaluates the quality of the available quantile forecasts.
    - **80% interval coverage:** Fraction of actual observations inside the q10–q90 interval.
    - **Mean interval width:** Average width of the q10–q90 prediction interval.
    """)


# --------------------------------------------------
# RARE-DAY ANALYSIS
# --------------------------------------------------

elif section == "Rare-Day Analysis":

    st.header("Rare-Day Performance")

    st.markdown("""
    The evaluation separates ordinary days from unusual operating conditions.
    This helps identify whether a model performs consistently across different
    demand regimes.
    """)

    rare_order = [
        "normal",
        "holiday",
        "high_temperature",
        "high_temperature_and_holiday"
    ]

    available_types = rare["rare_day_type"].dropna().unique().tolist()

    selected_type = st.selectbox(
        "Select day category",
        options=available_types
    )

    filtered = rare[rare["rare_day_type"] == selected_type].copy()

    if not filtered.empty:
        st.write(f"Observations: {int(filtered['observations'].iloc[0]):,}")

        fig = px.bar(
            filtered.sort_values("MAE"),
            x="model",
            y="MAE",
            color="model",
            title=f"MAE by model — {selected_type}",
            labels={"MAE": "MAE (MW)", "model": "Model"}
        )
        fig.update_layout(showlegend=False, xaxis_tickangle=-20)
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            filtered[["model", "observations", "MAE", "RMSE"]].round(3),
            use_container_width=True,
            hide_index=True
        )

    st.subheader("All rare-day results")

    pivot = rare.pivot_table(
        index="rare_day_type",
        columns="model",
        values="MAE"
    )
    st.dataframe(pivot.round(2), use_container_width=True)

    st.warning(
        "The combined high-temperature and holiday category contains only "
        "24 test observations. Interpret its metrics cautiously."
    )


# --------------------------------------------------
# FORECAST EXPLORER
# --------------------------------------------------

elif section == "Forecast Explorer":

    st.header("Interactive Forecast Explorer")

    st.markdown("""
    Select a 2024 forecast origin to compare actual demand with Chronos-3
    and the retrieval-augmented blend.
    """)

    origins = sorted(forecasts["forecast_origin"].dropna().unique())

    selected_origin = st.selectbox(
        "Select forecast date",
        options=origins,
        index=0
    )

    day = forecasts[
        forecasts["forecast_origin"] == selected_origin
    ].copy()

    day = day.sort_values("target_timestamp")

    if day.empty:
        st.warning("No forecast data found for this date.")
        st.stop()

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=day["target_timestamp"],
            y=day["actual"],
            mode="lines",
            name="Actual demand",
            line=dict(width=3)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=day["target_timestamp"],
            y=day["chronos_prediction"],
            mode="lines",
            name="Chronos-3",
            line=dict(dash="dash")
        )
    )

    fig.add_trace(
        go.Scatter(
            x=day["target_timestamp"],
            y=day["blend_q50"],
            mode="lines",
            name="Chronos + Retrieval",
            line=dict(width=2)
        )
    )

    fig.add_trace(
        go.Scatter(
            x=day["target_timestamp"],
            y=day["blend_q90"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            name="Upper interval"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=day["target_timestamp"],
            y=day["blend_q10"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(100, 149, 237, 0.16)",
            name="Blend 80% interval"
        )
    )

    fig.update_layout(
        title=f"24-hour demand forecast — {selected_origin}",
        xaxis_title="Time",
        yaxis_title="Electricity demand (MW)",
        hovermode="x unified",
        legend_title="Forecast"
    )

    st.plotly_chart(fig, use_container_width=True)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Actual mean demand",
        f'{day["actual"].mean():.2f} MW'
    )

    col2.metric(
        "Chronos-3 MAE",
        f'{(day["actual"] - day["chronos_prediction"]).abs().mean():.2f} MW'
    )

    col3.metric(
        "Blend MAE",
        f'{(day["actual"] - day["blend_q50"]).abs().mean():.2f} MW'
    )

    st.subheader("Hourly forecast data")

    table = day[
        [
            "target_timestamp",
            "actual",
            "chronos_prediction",
            "blend_q50",
            "blend_q10",
            "blend_q90"
        ]
    ].copy()

    table.columns = [
        "Timestamp",
        "Actual (MW)",
        "Chronos prediction (MW)",
        "Blend median (MW)",
        "Blend q10 (MW)",
        "Blend q90 (MW)"
    ]

    st.dataframe(
        table.round(2),
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# METHODOLOGY AND LIMITATIONS
# --------------------------------------------------

elif section == "Methodology & Limitations":

    st.header("Methodology")

    st.subheader("Dataset")

    st.markdown("""
    - Location: Delhi, India.
    - Period: January 2019 to December 2024.
    - Resolution: Hourly.
    - Electricity data: NITI Aayog ICED.
    - Weather data: ERA5 through Open-Meteo.
    - Training period: 2019–2022.
    - Validation period: 2023.
    - Test period: 2024.
    - Historical lookback: 168 hours.
    - Forecast horizon: 24 hours.
    """)

    st.subheader("Retrieval configuration")

    st.markdown("""
    - Similarity method: Global standardized Euclidean distance.
    - Retrieval bank: Training data only.
    - Selected number of neighbours: k = 20.
    - Configuration selection: Validation mean pinball loss.
    - Blend weight: Chronos 90%, retrieval 10%.
    - Blend weight selection: Validation data only.
    """)

    st.subheader("Limitations")

    st.markdown("""
    1. Weather data represents one ERA5 grid point near central Delhi, not
       a spatial average of the entire city.
    2. NITI Aayog ICED was used as the approved electricity source instead
       of the Delhi SLDC source specified in the original assignment protocol.
    3. The foundation-model experiment uses Chronos-3 Tiny; TimesFM and
       Moirai were not evaluated.
    4. The reported quantile evaluation uses q10, q50 and q90, not all
       nine quantiles requested in the assignment.
    5. CRPS is not reported.
    6. The experiments do not establish results across three independent
       random seeds or reproduction within the assignment's ±2% criterion.
    7. GIFT-Eval was not used as an evaluation dataset.
    8. Retrieval augmentation produced mixed results: the blend improved
       test RMSE and interval coverage slightly, but its test MAE was
       marginally higher than demand-only Chronos-3.
    """)

    st.subheader("Interpretation")

    st.info(
        "The results demonstrate that retrieval augmentation is not "
        "universally beneficial. Its effect depends on the day category "
        "and evaluation metric. Chronos-3 demand-only remains the strongest "
        "model by overall test MAE."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "ML Capstone | Team 43 | Delhi Electricity Demand Forecasting | "
    "Results generated from saved experiment outputs"
)
