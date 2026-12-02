
import os
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Project 15A | Advertising Intelligence",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Advertising Campaign Intelligence Dashboard")
st.caption(
    "Project 15A | Explainable Machine Learning for "
    "Advertising Campaign Fatigue Prediction"
)

RESULTS = "results"

# --------------------------------------------------
# LOAD PROJECT DATA
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(
        f"{RESULTS}/07_selected_model.joblib"
    )

@st.cache_data
def load_data():
    return joblib.load(
        f"{RESULTS}/07_processed_sample.joblib"
    )

@st.cache_data
def load_csv(filename):
    return pd.read_csv(f"{RESULTS}/{filename}")

try:
    saved = load_model()
    df = load_data()

    model = saved["model"]
    model_name = saved["model_name"]
    feature_columns = saved["feature_columns"]

    validation = load_csv(
        "02_model_comparison_validation.csv"
    )

    test = load_csv(
        "02_model_comparison_test.csv"
    )

    segments = load_csv(
        "14_corrected_user_segments.csv"
    )

    campaign_frequency = load_csv(
        "15_campaign_fatigue_comparison.csv"
    )

    campaign_overall = load_csv(
        "13_campaign_overall_performance.csv"
    )

    feature_importance = load_csv(
        "06_feature_importance.csv"
    )

except Exception as e:
    st.error(f"Could not load project files: {e}")
    st.stop()

# Reconstruct category-frequency mappings from training period
train_df = df[df["day"] < 14].copy()

categorical_columns = (
    ["campaign"] + [f"cat{i}" for i in range(1, 10)]
)

frequency_maps = {
    col: train_df[col].value_counts(normalize=True)
    for col in categorical_columns
}

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select dashboard section",
    [
        "Project Overview",
        "User Engagement",
        "Campaign Intelligence",
        "Conversion Prediction",
        "Model Explainability"
    ]
)

st.sidebar.divider()
st.sidebar.write("**Selected model:**", model_name)
st.sidebar.write("**Dataset:** Criteo Attribution Modeling")
st.sidebar.write("**Sample:** 3% of original dataset")

# --------------------------------------------------
# 1. PROJECT OVERVIEW
# --------------------------------------------------

if page == "Project Overview":

    st.header("Project Overview")

    total_impressions = len(df)
    total_users = df["uid"].nunique()
    total_campaigns = df["campaign"].nunique()
    conversion_rate = df["y"].mean() * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Impressions", f"{total_impressions:,}")
    c2.metric("Unique Users", f"{total_users:,}")
    c3.metric("Campaigns", f"{total_campaigns:,}")
    c4.metric("Conversion Rate", f"{conversion_rate:.2f}%")

    st.subheader("Model Performance")

    model_results = test[
        test["Model"] == model_name
    ]

    if not model_results.empty:
        result = model_results.iloc[0]

        a, b, c, d = st.columns(4)

        a.metric("ROC-AUC", f"{result['ROC-AUC']:.4f}")
        b.metric("PR-AUC", f"{result['PR-AUC']:.4f}")
        c.metric("Precision", f"{result['Precision']:.4f}")
        d.metric("Recall", f"{result['Recall']:.4f}")

    st.subheader("Model Comparison")

    display_columns = [
        "Model", "ROC-AUC", "PR-AUC",
        "Brier", "LogLoss", "Precision", "Recall", "F1"
    ]

    st.dataframe(
        test[display_columns].round(4),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Validation Results")

    st.dataframe(
        validation[display_columns].round(4),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "The winning model is selected using validation PR-AUC. "
        "Test results are reported separately."
    )

# --------------------------------------------------
# 2. USER ENGAGEMENT
# --------------------------------------------------

elif page == "User Engagement":

    st.header("User Engagement Analysis")

    st.write(
        "Comparison of conversion behaviour based on whether "
        "a user had clicked before the current impression."
    )

    frequency_order = ["1", "2", "3", "4-5", "6-10", "11+"]

    segments["frequency_band"] = segments["frequency_band"].astype(str)

    segment_pivot = segments.pivot(
        index="frequency_band",
        columns="user_segment",
        values="conversion_rate"
    ).reindex(frequency_order) * 100

    st.subheader("Conversion Rate by Exposure Frequency")

    fig, ax = plt.subplots(figsize=(10, 5))

    for column in segment_pivot.columns:
        ax.plot(
            frequency_order,
            segment_pivot[column].values,
            marker="o",
            label=column
        )

    ax.set_xlabel("Exposure Frequency")
    ax.set_ylabel("Conversion Rate (%)")
    ax.set_title("Conversion Rate by Exposure Frequency")
    ax.legend()
    ax.grid(alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Segment Data")

    display_segments = segments.copy()
    display_segments["conversion_rate"] *= 100

    st.dataframe(
        display_segments.round(3),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Engagement is defined using clicks before the impression. "
        "These are observational associations, not causal effects."
    )

# --------------------------------------------------
# 3. CAMPAIGN INTELLIGENCE
# --------------------------------------------------

elif page == "Campaign Intelligence":

    st.header("Campaign Intelligence")

    st.write(
        "Explore campaign conversion performance and "
        "potential frequency-related fatigue signals."
    )

    supported = campaign_frequency[
        campaign_frequency["supported"] == True
    ].copy()

    st.metric(
        "Campaigns with sufficient support",
        f"{len(supported)} / {len(campaign_frequency)}"
    )

    st.subheader("Campaign Performance")

    campaign_overall["conversion_rate_pct"] = (
        campaign_overall["conversion_rate"] * 100
    )

    top_campaigns = campaign_overall.nlargest(
        15, "impressions"
    )

    st.bar_chart(
        top_campaigns.set_index("campaign")[
            "conversion_rate_pct"
        ]
    )

    st.subheader("Potential Fatigue Signals")

    sort_choice = st.selectbox(
        "Choose campaign pattern",
        [
            "Largest conversion declines",
            "Largest conversion increases"
        ]
    )

    if sort_choice == "Largest conversion declines":
        selected_campaigns = supported.nsmallest(
            10, "change_percentage_points"
        )
    else:
        selected_campaigns = supported.nlargest(
            10, "change_percentage_points"
        )

    st.dataframe(
        selected_campaigns.round(4),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Frequency comparisons are descriptive. They do not "
        "establish that repeated exposure causes fatigue."
    )

# --------------------------------------------------
# 4. CONVERSION PREDICTION
# --------------------------------------------------

elif page == "Conversion Prediction":

    st.header("Interactive Conversion Prediction")

    st.write(
        "Enter impression characteristics to estimate the "
        "conversion probability using the trained XGBoost model."
    )

    st.warning(
        "This is an illustrative model prediction, not a "
        "guarantee of an actual conversion."
    )

    with st.form("prediction_form"):

        st.subheader("Exposure Information")

        col1, col2 = st.columns(2)

        with col1:
            frequency = st.number_input(
                "Campaign exposure frequency",
                min_value=1,
                max_value=200,
                value=1
            )

            past_clicks = st.number_input(
                "Previous clicks",
                min_value=0,
                max_value=200,
                value=0
            )

            hours_since_previous = st.number_input(
                "Hours since previous impression",
                min_value=-24.0,
                max_value=10000.0,
                value=-24.0
            )

            hours_since_last_click = st.number_input(
                "Hours since last click (-1 if none)",
                min_value=-1.0,
                max_value=100000.0,
                value=-1.0
            )

        with col2:
            user_total_exposures = st.number_input(
                "Total user exposures so far",
                min_value=1,
                max_value=10000,
                value=1
            )

            user_campaigns_seen = st.number_input(
                "Different campaigns seen so far",
                min_value=1,
                max_value=1000,
                value=1
            )

            cost_default = float(df["cost"].median())

            cost = st.number_input(
                "Impression cost",
                min_value=0.0,
                value=cost_default,
                format="%.6f"
            )

        st.subheader("Campaign Selection")

        campaign_options = (
            df["campaign"].value_counts().head(50).index.tolist()
        )

        selected_campaign = st.selectbox(
            "Campaign ID",
            campaign_options
        )

        st.subheader("Category Selection")

        selected_categories = {}

        for i in range(1, 10):

            col = f"cat{i}"

            options = (
                df[col].value_counts().head(30).index.tolist()
            )

            selected_categories[col] = st.selectbox(
                f"Category {i}",
                options
            )

        submitted = st.form_submit_button(
            "Predict Conversion Probability"
        )

    if submitted:

        # Build the same numerical features used in training
        row = {
            "freq": frequency,
            "past_clicks": past_clicks,
            "clicked_before": int(past_clicks > 0),
            "hours_since_prev_imp": hours_since_previous,
            "first_exposure": int(frequency == 1),
            "user_total_exposures_so_far": user_total_exposures,
            "user_campaigns_seen_so_far": user_campaigns_seen,
            "no_prior_click_signal": int(
                hours_since_last_click < 0
            ),
            "hours_since_last_click": hours_since_last_click,
            "cost": cost
        }

        # Add training-derived frequency encodings
        row["campaign_freq_enc"] = float(
            frequency_maps["campaign"].get(
                selected_campaign, 0
            )
        )

        for col, value in selected_categories.items():

            row[col + "_freq_enc"] = float(
                frequency_maps[col].get(value, 0)
            )

        input_df = pd.DataFrame(
            [row],
            columns=feature_columns
        )

        probability = model.predict_proba(
            input_df
        )[0, 1]

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            "Predicted Conversion Probability",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))

        st.write(
            "The model estimates the probability of conversion "
            "for the supplied impression characteristics."
        )

        st.caption(
            "The model's output is an estimate based on historical "
            "training data. It is not a causal estimate of the "
            "effect of changing exposure frequency."
        )

# --------------------------------------------------
# 5. MODEL EXPLAINABILITY
# --------------------------------------------------

elif page == "Model Explainability":

    st.header("Model Explainability")

    st.write(
        "SHAP explains how input features contribute to "
        "the model's predictions."
    )

    shap_path = f"{RESULTS}/06_shap_summary.png"

    if os.path.exists(shap_path):

        st.subheader("SHAP Summary Plot")

        st.image(
            shap_path,
            use_container_width=True
        )

    st.subheader("Feature Importance")

    importance = feature_importance.copy()

    importance.columns = [
        "Feature", "Mean Absolute SHAP"
    ]

    importance = importance.sort_values(
        "Mean Absolute SHAP",
        ascending=False
    )

    st.bar_chart(
        importance.set_index("Feature")
    )

    st.dataframe(
        importance.round(5),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Mean absolute SHAP measures the average magnitude "
        "of a feature's contribution. It does not indicate "
        "causation."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Project 15A | Explainable Machine Learning for "
    "Advertising Campaign Fatigue Prediction"
)
