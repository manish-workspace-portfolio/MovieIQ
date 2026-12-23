# ============================================================
# MOVIEIQ - PREDICTIVE ANALYTICS ON FILM SUCCESS
# STAGE 5: STREAMLIT DASHBOARD & DEPLOYMENT
# ============================================================


# 1. IMPORT REQUIRED LIBRARIES

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import json

from pathlib import Path


# 2. CONFIGURE STREAMLIT PAGE

st.set_page_config(
    page_title="MovieIQ | Film Success Prediction",
    page_icon="🎬",
    layout="wide"
)

# 3. DEFINE PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = (
    PROJECT_ROOT /
    "data" /
    "processed" /
    "movies_cleaned.csv"
)

MODEL_PATH = (
    PROJECT_ROOT /
    "models" /
    "movieiq_random_forest_reproducible.joblib"
)

METADATA_PATH = (
    PROJECT_ROOT /
    "models" /
    "reproducible_model_metadata.json"
)

ASSETS_PATH = PROJECT_ROOT / "assets"


# 4. LOAD CLEANED DATASET

@st.cache_data
def load_dataset():

    return pd.read_csv(DATA_PATH)


# 5. LOAD TRAINED MACHINE LEARNING MODEL

@st.cache_resource
def load_model():

    return joblib.load(MODEL_PATH)


# 6. LOAD MODEL METADATA

@st.cache_data
def load_metadata():

    with open(METADATA_PATH, "r") as file:

        return json.load(file)


# 7. VERIFY REQUIRED FILES

required_files = [
    DATA_PATH,
    MODEL_PATH,
    METADATA_PATH
]

for file_path in required_files:

    if not file_path.exists():

        st.error(
            f"Required project file not found: {file_path.name}"
        )

        st.stop()


# 8. LOAD PROJECT COMPONENTS

try:

    df = load_dataset()

    model = load_model()

    metadata = load_metadata()

except Exception as error:

    st.error(f"Project loading error: {error}")

    st.stop()


# 9. APPLICATION HEADER

st.title("🎬 MovieIQ")

st.subheader(
    "Predictive Analytics on Film Success"
)

st.write(
    """
    MovieIQ is a predictive analytics application
    designed to analyse movie characteristics and
    estimate whether a movie will be successful.
    """
)

st.divider()


# 10. DISPLAY PROJECT STATUS

st.success(
    "Dataset, trained Random Forest model and metadata loaded successfully."
)

st.caption(
    "Stage 5 | Streamlit Dashboard & Deployment"
)

# ============================================================
# SIDEBAR FILTERS
# ============================================================

# 11. SIDEBAR CONFIGURATION

st.sidebar.title("🎬 MovieIQ Filters")

st.sidebar.write(
    "Explore movies using the available filters."
)


# 12. GENRE FILTER

genre_options = sorted(
    df["genres"].dropna().unique().tolist()
)

selected_genre = st.sidebar.selectbox(
    "Select Movie Genre",
    ["All Genres"] + genre_options
)


# 13. MINIMUM VOTE AVERAGE FILTER

minimum_vote = st.sidebar.slider(
    "Minimum Vote Average",
    min_value=0.0,
    max_value=10.0,
    value=0.0,
    step=0.1
)


# 14. APPLY SIDEBAR FILTERS

filtered_df = df.copy()

if selected_genre != "All Genres":

    filtered_df = filtered_df[
        filtered_df["genres"] == selected_genre
    ]

filtered_df = filtered_df[
    filtered_df["vote_average"] >= minimum_vote
]


# 15. DISPLAY FILTER SUMMARY

st.sidebar.divider()

st.sidebar.metric(
    "Filtered Movies",
    len(filtered_df)
)

# ============================================================
# DATASET OVERVIEW AND FILTERED MOVIE ANALYSIS
# ============================================================

# 16. DATASET OVERVIEW

st.header("📊 Movie Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Total Movies",
        f"{len(df):,}"
    )

with col2:

    st.metric(
        "Filtered Movies",
        f"{len(filtered_df):,}"
    )

with col3:

    average_rating = filtered_df["vote_average"].mean()

    st.metric(
        "Average Vote Rating",
        f"{average_rating:.2f}" if pd.notna(average_rating) else "N/A"
    )

with col4:

    success_rate = filtered_df["success"].mean() * 100

    st.metric(
        "Movie Success Rate",
        f"{success_rate:.2f}%" if pd.notna(success_rate) else "N/A"
    )


# 17. FILTERED MOVIE ANALYSIS

st.divider()

st.subheader("🎥 Filtered Movie Analysis")

if not filtered_df.empty:

    display_columns = [
        "title",
        "genres",
        "budget",
        "revenue",
        "vote_average",
        "success"
    ]

    st.dataframe(
        filtered_df[display_columns],
        width="stretch",
        hide_index=True
    )

else:

    st.warning(
        "No movies match the selected filters. "
        "Please adjust your sidebar selections."
    )

# ============================================================
# EDA VISUALISATIONS - DYNAMIC FILTERED ANALYSIS
# ============================================================

st.divider()

st.header("📈 Exploratory Data Analysis")

st.write(
    "Explore movie characteristics, box-office performance "
    "and success patterns using the selected filters."
)

if filtered_df.empty:

    st.warning(
        "No movies match the selected filters. "
        "Please adjust your genre or minimum vote average."
    )

else:

    # --------------------------------------------------------
    # 1. MOVIE SUCCESS DISTRIBUTION
    # --------------------------------------------------------

    st.subheader("1. Movie Success Distribution")

    success_counts = (
        filtered_df["success"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        ["Unsuccessful", "Successful"],
        success_counts.values
    )

    ax.set_title("Movie Success Distribution")
    ax.set_ylabel("Number of Movies")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # 2. GENRE-WISE SUCCESS RATE
    # --------------------------------------------------------

    st.subheader("2. Genre-wise Movie Success Rate")

    genre_success = (
        filtered_df.groupby("genres")["success"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        genre_success.index.astype(str),
        genre_success.values
    )

    ax.set_title("Genre-wise Movie Success Rate")
    ax.set_ylabel("Success Rate (%)")
    ax.set_xlabel("Movie Genre")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # 3. POPULARITY VS SUCCESS
    # --------------------------------------------------------

    st.subheader("3. Popularity vs Movie Success")

    popularity_data = [
        filtered_df.loc[
            filtered_df["success"] == status,
            "popularity"
        ].dropna()
        for status in [0, 1]
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    valid_popularity = [
        values for values in popularity_data
        if not values.empty
    ]

    valid_positions = [
        status for status, values in zip(
            [0, 1], popularity_data
        )
        if not values.empty
    ]

    if valid_popularity:

        ax.boxplot(
            valid_popularity,
            positions=valid_positions,
            widths=0.5
        )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Unsuccessful", "Successful"])
    ax.set_title("Popularity vs Movie Success")
    ax.set_ylabel("Popularity")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # 4. RUNTIME VS SUCCESS
    # --------------------------------------------------------

    st.subheader("4. Runtime vs Movie Success")

    runtime_data = [
        filtered_df.loc[
            filtered_df["success"] == status,
            "runtime"
        ].dropna()
        for status in [0, 1]
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    valid_runtime = [
        values for values in runtime_data
        if not values.empty
    ]

    valid_positions = [
        status for status, values in zip(
            [0, 1], runtime_data
        )
        if not values.empty
    ]

    if valid_runtime:

        ax.boxplot(
            valid_runtime,
            positions=valid_positions,
            widths=0.5
        )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Unsuccessful", "Successful"])
    ax.set_title("Runtime vs Movie Success")
    ax.set_ylabel("Runtime (Minutes)")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # 5. VOTE AVERAGE VS SUCCESS
    # --------------------------------------------------------

    st.subheader("5. Audience Rating vs Movie Success")

    rating_data = [
        filtered_df.loc[
            filtered_df["success"] == status,
            "vote_average"
        ].dropna()
        for status in [0, 1]
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    valid_rating = [
        values for values in rating_data
        if not values.empty
    ]

    valid_positions = [
        status for status, values in zip(
            [0, 1], rating_data
        )
        if not values.empty
    ]

    if valid_rating:

        ax.boxplot(
            valid_rating,
            positions=valid_positions,
            widths=0.5
        )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Unsuccessful", "Successful"])
    ax.set_title("Audience Rating vs Movie Success")
    ax.set_ylabel("Average Vote Rating")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # --------------------------------------------------------
    # 6. BUDGET VS BOX OFFICE REVENUE
    # --------------------------------------------------------

    st.subheader("6. Movie Budget vs Box Office Revenue")

    budget_revenue_df = (
        filtered_df[["budget", "revenue"]]
        .copy()
        .dropna()
    )

    budget_revenue_df = budget_revenue_df[
        (budget_revenue_df["budget"] > 0)
        & (budget_revenue_df["revenue"] > 0)
    ]

    st.caption(
        f"Valid positive budget-revenue records: "
        f"{len(budget_revenue_df):,}"
    )

    if not budget_revenue_df.empty:

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.scatter(
            budget_revenue_df["budget"],
            budget_revenue_df["revenue"],
            alpha=0.65
        )

        ax.set_xscale("log")
        ax.set_yscale("log")

        ax.set_title("Movie Budget vs Box Office Revenue")
        ax.set_xlabel("Production Budget (Log Scale)")
        ax.set_ylabel("Box Office Revenue (Log Scale)")

        ax.grid(True, alpha=0.25)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    else:

        st.info(
            "No valid positive budget and revenue records "
            "are available for the selected filters."
        )

    # --------------------------------------------------------
    # 7. MOVIE GENRE DISTRIBUTION
    # --------------------------------------------------------

    st.subheader("7. Movie Genre Distribution")

    genre_counts = (
        filtered_df["genres"]
        .dropna()
        .astype(str)
        .value_counts()
        .head(10)
        .sort_values()
    )

    if not genre_counts.empty:

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.barh(
            genre_counts.index,
            genre_counts.values
        )

        ax.set_title("Top 10 Movie Genres by Number of Movies")
        ax.set_xlabel("Number of Movies")
        ax.set_ylabel("Movie Genre")
        ax.grid(axis="x", alpha=0.25)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    else:

        st.info("No genre information is available.")

    # --------------------------------------------------------
    # 8. CORRELATION HEATMAP
    # --------------------------------------------------------

    st.subheader("8. Correlation Between Movie Features")

    correlation_columns = [
        "budget",
        "revenue",
        "popularity",
        "runtime",
        "vote_average"
    ]

    available_columns = [
        column for column in correlation_columns
        if column in filtered_df.columns
    ]

    correlation_df = (
        filtered_df[available_columns]
        .apply(pd.to_numeric, errors="coerce")
        .dropna()
    )

    if (
        len(available_columns) >= 2
        and len(correlation_df) >= 2
    ):

        correlation_matrix = correlation_df.corr()

        fig, ax = plt.subplots(figsize=(9, 6))

        image = ax.imshow(
            correlation_matrix,
            cmap="coolwarm",
            vmin=-1,
            vmax=1
        )

        ax.set_xticks(range(len(correlation_matrix.columns)))
        ax.set_yticks(range(len(correlation_matrix.columns)))

        ax.set_xticklabels(
            correlation_matrix.columns,
            rotation=45,
            ha="right"
        )

        ax.set_yticklabels(correlation_matrix.columns)

        ax.set_title("Correlation Between Movie Features")

        for row in range(len(correlation_matrix)):
            for column in range(len(correlation_matrix)):

                ax.text(
                    column,
                    row,
                    f"{correlation_matrix.iloc[row, column]:.2f}",
                    ha="center",
                    va="center"
                )

        fig.colorbar(
            image,
            ax=ax,
            label="Correlation Coefficient"
        )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    else:

        st.info(
            "Insufficient numerical data for the correlation heatmap."
        )

# ============================================================
# END OF DYNAMIC EDA SECTION
# ============================================================

# ============================================================
# STATISTICAL TESTING RESULTS
# ============================================================

# 24. STATISTICAL ANALYSIS SECTION

st.divider()

st.header("📊 Statistical Testing Results")

st.write(
    "This section presents the results of the Chi-Square "
    "Test of Independence conducted during Stage 3."
)


# 25. CHI-SQUARE TEST RESULTS

st.subheader("Chi-Square Test of Independence")

chi_col1, chi_col2, chi_col3 = st.columns(3)

with chi_col1:

    st.metric(
        "Chi-Square Statistic",
        "1.7731"
    )

with chi_col2:

    st.metric(
        "P-value",
        "0.994569"
    )

with chi_col3:

    st.metric(
        "Degrees of Freedom",
        "9"
    )


# 26. ADDITIONAL STATISTICAL MEASURES

st.subheader("Additional Statistical Measures")

measure_col1, measure_col2, measure_col3 = st.columns(3)

with measure_col1:

    st.metric(
        "Cramer's V",
        "0.0298"
    )

with measure_col2:

    st.metric(
        "Minimum Expected Frequency",
        "34.93"
    )

with measure_col3:

    st.metric(
        "Expected Frequencies Below 5",
        "0"
    )


# 27. STATISTICAL INTERPRETATION

st.subheader("Statistical Interpretation")

st.info(
    "The Chi-Square Test evaluates whether movie genre "
    "and movie success are statistically associated."
)

st.info(
    "Conclusion: Fail to reject the null hypothesis."
)

st.write(
    """
    The p-value of 0.994569 is greater than the
    significance level of 0.05.

    Therefore, there is insufficient statistical evidence
    of an association between movie genre and movie success.

    Cramer's V of 0.0298 indicates a very weak association
    between the two categorical variables.

    The minimum expected frequency is 34.93, and no expected
    frequencies are below 5, satisfying the expected-frequency
    condition for the Chi-Square test.
    """
)


# 28. STATISTICAL SIGNIFICANCE STATUS

if 0.994569 < 0.05:

    st.warning(
        "Statistically significant association detected."
    )

else:

    st.warning(
        "No statistically significant association detected "
        "at the 5% significance level."
    )

# ============================================================
# 29. WELCH INDEPENDENT-SAMPLES T-TEST
# ============================================================

st.divider()

st.subheader("Welch Independent-Samples T-Test")

st.write(
    "This test examines whether average movie popularity "
    "differs significantly between successful and "
    "unsuccessful movies."
)

# VERIFIED STAGE 3 RESULTS

ttest_col1, ttest_col2, ttest_col3 = st.columns(3)

with ttest_col1:

    st.metric(
        "T-Statistic",
        "2.0617"
    )

with ttest_col2:

    st.metric(
        "P-Value",
        "0.039682"
    )

with ttest_col3:

    st.metric(
        "Significance Level",
        "0.05"
    )


# GROUP COMPARISON

st.subheader("Popularity Comparison")

mean_col1, mean_col2 = st.columns(2)

with mean_col1:

    st.metric(
        "Successful Movies Mean Popularity (n = 1,614)",
        "50.7333"
    )

with mean_col2:

    st.metric(
        "Unsuccessful Movies Mean Popularity (n = 386)",
        "47.4041"
    )


# HYPOTHESIS

st.subheader("Hypothesis Testing")

st.write(
    """
    **Null Hypothesis (H0):**

    There is no significant difference in average popularity
    between successful and unsuccessful movies.

    **Alternative Hypothesis (H1):**

    There is a significant difference in average popularity
    between successful and unsuccessful movies.
    """
)


# STATISTICAL INTERPRETATION

st.subheader("T-Test Interpretation")

st.info(
    """
    The p-value is 0.039682, which is lower than
    the significance level of 0.05.
    """
)

st.success(
    "Conclusion: Reject the null hypothesis."
)

st.write(
    """
    The results indicate a statistically significant
    difference in popularity between successful and
    unsuccessful movies.

    Successful movies have a higher average popularity
    (50.7333) compared with unsuccessful movies (47.4041).

    Therefore, the analysis provides statistical evidence
    that movie popularity differs between the two
    success categories.
    """
)

# ============================================================
# END OF T-TEST RESULTS
# ============================================================

# ============================================================
# INTERACTIVE MOVIE SUCCESS PREDICTION
# ============================================================

# 29. PREDICTION SECTION

st.divider()

st.header("🎬 Interactive Movie Success Prediction")

st.write(
    """
    Enter the proposed movie characteristics below.
    MovieIQ will use its trained Random Forest model
    to estimate whether the movie is likely to succeed.
    """
)


# 30. DEFINE MODEL INPUT FEATURES

model_features = metadata["features"]

genre_prediction_options = [
    feature.replace("genre_", "")
    for feature in model_features
    if feature.startswith("genre_")
]


# 31. CREATE PREDICTION INPUT FORM

st.subheader("Enter Movie Characteristics")

with st.form("movie_prediction_form"):

    prediction_col1, prediction_col2 = st.columns(2)

    with prediction_col1:

        prediction_budget = st.number_input(
            "Movie Budget",
            min_value=0.0,
            value=10000000.0,
            step=1000000.0,
            help="Enter the estimated movie production budget."
        )

    with prediction_col2:

        prediction_runtime = st.number_input(
            "Movie Runtime (Minutes)",
            min_value=1,
            max_value=500,
            value=120,
            step=1
        )

    prediction_genre = st.selectbox(
        "Select Movie Genre",
        genre_prediction_options
    )

    prediction_button = st.form_submit_button(
        "🔮 Predict Movie Success",
        width="stretch"
    )


# 32. GENERATE MOVIE SUCCESS PREDICTION

if prediction_button:

    # Create an input dataframe with the exact
    # feature names and order used during training.

    prediction_input = pd.DataFrame(
        0,
        index=[0],
        columns=model_features
    )

    # Insert numerical features.

    prediction_input["budget"] = prediction_budget

    prediction_input["runtime"] = prediction_runtime

    # Activate the selected genre feature.

    selected_genre_feature = f"genre_{prediction_genre}"

    if selected_genre_feature not in prediction_input.columns:

        st.error(
            "Selected genre does not match the trained model features."
        )

    else:

        prediction_input.loc[
            0,
            selected_genre_feature
        ] = 1

        # Generate prediction.

        prediction = model.predict(prediction_input)[0]

        # Generate probability.

        prediction_probabilities = model.predict_proba(
            prediction_input
        )[0]

        model_classes = list(model.classes_)

        success_class_index = model_classes.index(1)

        success_probability = prediction_probabilities[
            success_class_index
        ]

        # Display prediction results.

        st.divider()

        st.subheader("MovieIQ Prediction Results")

        if prediction == 1:

            st.success(
                "Prediction: Movie Likely to Succeed"
            )

        else:

            st.warning(
                "Prediction: Movie Likely to Be Unsuccessful"
            )

        st.metric(
            "Model-estimated Success Probability",
            f"{success_probability:.2%}"
        )

        st.progress(float(success_probability))

        st.caption(
            "This percentage is the Random Forest model's "
            "estimated probability, not a guarantee of actual success."
        )

        # Display submitted movie characteristics.

        st.subheader("Submitted Movie Characteristics")

        st.write(
            f"**Budget:** {prediction_budget:,.0f}"
        )

        st.write(
            f"**Runtime:** {prediction_runtime} minutes"
        )

        st.write(
            f"**Genre:** {prediction_genre}"
        )

# ============================================================
# MODEL PERFORMANCE AND PREDICTION LIMITATIONS
# ============================================================

# 33. MODEL PERFORMANCE

st.divider()

st.header("📊 Model Performance & Evaluation")

st.write(
    "This section presents the evaluation metrics "
    "of the trained Random Forest classification model."
)

# Retrieve evaluation metrics from model metadata.

accuracy = metadata["accuracy"]
balanced_accuracy = metadata["balanced_accuracy"]
precision = metadata["precision"]
recall = metadata["recall"]
f1 = metadata["f1_score"]
roc_auc = metadata["roc_auc"]

# Display model performance metrics.

metric_col1, metric_col2, metric_col3 = st.columns(3)

with metric_col1:
    st.metric("Accuracy", f"{accuracy:.2%}")

with metric_col2:
    st.metric("Balanced Accuracy", f"{balanced_accuracy:.2%}")

with metric_col3:
    st.metric("Precision", f"{precision:.2%}")

metric_col4, metric_col5, metric_col6 = st.columns(3)

with metric_col4:
    st.metric("Recall", f"{recall:.2%}")

with metric_col5:
    st.metric("F1 Score", f"{f1:.2%}")

with metric_col6:
    st.metric("ROC-AUC", f"{roc_auc:.4f}")


# 34. FEATURE IMPORTANCE

st.divider()

st.subheader("Important Factors Influencing Predictions")

feature_importance_df = pd.DataFrame({
    "Feature": metadata["features"],
    "Importance": model.feature_importances_
})

feature_importance_df = feature_importance_df.sort_values(
    by="Importance",
    ascending=False
)

st.dataframe(
    feature_importance_df,
    width="stretch",
    hide_index=True
)


# 35. MODEL LIMITATIONS

st.divider()

st.header("⚠️ Model Limitations")

st.write(
    """
    Although MovieIQ provides predictive insights, 
    its predictions have certain limitations:

    1. Limited Features:
       The model uses budget, runtime and genre-related
       features. Other factors may influence movie success.

    2. Dataset Limitations:
       Model performance depends on the quality,
       representativeness and reliability of the dataset.

    3. Prediction Uncertainty:
       Predictions represent estimates generated by
       the trained Random Forest model, not guaranteed outcomes.

    4. Model Generalisation:
       Performance on unseen real-world movies may differ
       from performance on the test dataset.

    5. ROC-AUC Limitation:
       The ROC-AUC score indicates limited ability
       to distinguish successful and unsuccessful movies.
    """
)

st.info(
    "MovieIQ should be treated as a decision-support "
    "tool rather than a guaranteed movie-success predictor."
)

# ============================================================
# PROJECT REFLECTION
# ============================================================

st.divider()

st.header("🎓 MovieIQ - Project Reflection")

st.write(
    """
    MovieIQ provides data-driven insights into potential
    movie success using historical movie characteristics
    and machine learning.
    """
)

with st.expander("Understanding Model Confidence and Limitations"):

    st.subheader("Prediction Confidence")

    st.info(
        "MovieIQ predictions should be treated as "
        "decision-support information, not guaranteed "
        "commercial outcomes."
    )

    st.subheader("Current Model Limitation")

    st.write(
        """
        The dataset does not fully capture real-world
        factors such as marketing expenditure,
        competition, distribution strategy and
        changing audience preferences.
        """
    )

    st.subheader("Future Improvements")

    st.write(
        """
        - Incorporate additional movie industry data.
        - Evaluate alternative machine learning algorithms.
        - Improve model generalisation.
        - Monitor prediction performance using new data.
        """
    )

# 36. FINAL APPLICATION MESSAGE

st.divider()

st.success(
    "MovieIQ Dashboard Successfully Loaded!"
)

st.caption(
    "MovieIQ | Predictive Analytics on Film Success | Stage 5"
)
