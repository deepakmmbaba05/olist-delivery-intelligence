
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Olist Delivery Intelligence",
    page_icon="📦",
    layout="wide"
)

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "Models" / "olist_late_delivery_model.joblib"

DATA_PATH = (
    PROJECT_DIR / "Dataset" / "Processed"
    / "olist_feature_engineered.csv"
)

# --------------------------------------------------
# LOAD MODEL AND DATA
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

try:
    bundle = load_model()
    df = load_data()

    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("📦 Olist Intelligence")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home Dashboard",
        "Late Delivery Prediction",
        "Model Performance",
        "Order Segmentation"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Olist E-commerce ML Project")

# --------------------------------------------------
# HOME DASHBOARD
# --------------------------------------------------

if page == "Home Dashboard":

    st.title("Olist Delivery Intelligence")
    st.write(
        "Machine learning application for analysing "
        "and predicting late deliveries."
    )

    total_orders = len(df)
    late_orders = int(df["is_late"].sum())
    on_time_orders = total_orders - late_orders
    late_percentage = late_orders / total_orders * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Orders", f"{total_orders:,}")
    col2.metric("On-Time Orders", f"{on_time_orders:,}")
    col3.metric("Late Orders", f"{late_orders:,}")
    col4.metric("Late Delivery Rate", f"{late_percentage:.2f}%")

    st.subheader("Delivery Status Distribution")

    status_data = pd.DataFrame({
        "Status": ["On Time", "Late"],
        "Orders": [on_time_orders, late_orders]
    })

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=status_data, x="Status", y="Orders", ax=ax)
    ax.set_title("On-Time vs Late Deliveries")
    st.pyplot(fig)

    st.subheader("Project Overview")

    st.write("""
    This application uses a Decision Tree classification model
    to identify potentially late orders.

    It also includes model performance analysis and K-Means
    clustering to understand different order segments.
    """)

# --------------------------------------------------
# LATE DELIVERY PREDICTION
# --------------------------------------------------

elif page == "Late Delivery Prediction":

    st.title("Late Delivery Prediction")

    st.write(
        "Enter the order characteristics below to estimate "
        "whether the order may be delivered late."
    )

    # Identify feature types from fitted preprocessing pipeline
    numeric_columns = []
    categorical_columns = []
    numeric_defaults = {}
    categorical_options = {}

    for name, transformer, columns in preprocessor.transformers_:

        if name == "num":
            numeric_columns = list(columns)

            imputer = transformer.named_steps["imputer"]

            numeric_defaults = dict(
                zip(numeric_columns, imputer.statistics_)
            )

        elif name == "cat":
            categorical_columns = list(columns)

            encoder = transformer.named_steps["encoder"]

            categorical_options = dict(
                zip(categorical_columns, encoder.categories_)
            )

    st.subheader("Enter Order Details")

    user_values = {}

    with st.form("prediction_form"):

        for column in feature_columns:

            if column in numeric_columns:

                default_value = numeric_defaults.get(column, 0)

                if pd.isna(default_value):
                    default_value = 0

                user_values[column] = st.number_input(
                    column.replace("_", " ").title(),
                    value=float(default_value),
                    format="%.2f"
                )

            elif column in categorical_columns:

                options = list(categorical_options[column])

                user_values[column] = st.selectbox(
                    column.replace("_", " ").title(),
                    options=options
                )

        submitted = st.form_submit_button(
            "Predict Delivery Status"
        )

    if submitted:

        input_df = pd.DataFrame(
            [user_values],
            columns=feature_columns
        )

        try:
            processed_input = preprocessor.transform(input_df)
            prediction = model.predict(processed_input)[0]

            st.subheader("Prediction Result")

            if prediction == 1:
                st.error("⚠️ Predicted Status: Late Delivery")
                st.write(
                    "This order is classified as potentially late. "
                    "Consider reviewing it for possible intervention."
                )
            else:
                st.success("✅ Predicted Status: On-Time Delivery")
                st.write(
                    "This order is classified as likely to be delivered on time."
                )

            st.caption(
                "This is a model prediction, not a guarantee of actual delivery."
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

elif page == "Model Performance":

    st.title("Classification Model Performance")

    results = pd.DataFrame({
        "Model": [
            "Decision Tree",
            "Random Forest",
            "KNN",
            "Logistic Regression",
            "SVM"
        ],
        "Accuracy": [0.8625, 0.9206, 0.9140, 0.9189, 0.9189],
        "Precision": [0.2053, 0.6417, 0.2817, 0.5000, 0.0000],
        "Recall": [0.2422, 0.0492, 0.0383, 0.0006, 0.0000],
        "F1-Score": [0.2222, 0.0914, 0.0675, 0.0013, 0.0000]
    })

    st.dataframe(
        results.style.format({
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1-Score": "{:.2%}"
        }),
        use_container_width=True
    )

    st.subheader("Model Comparison")

    chart_data = results.set_index("Model")[
        ["Accuracy", "Precision", "Recall", "F1-Score"]
    ]

    st.bar_chart(chart_data)

    st.info(
        "Decision Tree was selected because it achieved the "
        "highest F1-score and recall among the five tested models."
    )

    st.warning(
        "The selected model has limited predictive performance. "
        "Its predictions should be used as decision-support signals, "
        "not as guaranteed delivery outcomes."
    )

# --------------------------------------------------
# ORDER SEGMENTATION
# --------------------------------------------------

elif page == "Order Segmentation":

    st.title("Order Segmentation")

    st.write(
        "Explore order groups generated using K-Means clustering."
    )

    cluster_features = [
        "total_price",
        "total_freight",
        "total_items",
        "promised_delivery_days"
    ]

    missing = [
        col for col in cluster_features if col not in df.columns
    ]

    if missing:
        st.error(f"Missing clustering features: {missing}")
        st.stop()

    cluster_data = df[cluster_features].copy()

    cluster_data = cluster_data.fillna(
        cluster_data.median()
    )

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(cluster_data)

    kmeans = KMeans(
        n_clusters=3,
        random_state=42,
        n_init=10
    )

    df_display = df.copy()
    df_display["Cluster"] = kmeans.fit_predict(scaled_data)

    st.subheader("Cluster Distribution")

    cluster_counts = (
        df_display["Cluster"].value_counts().sort_index()
    )

    st.bar_chart(cluster_counts)

    st.subheader("Cluster Characteristics")

    cluster_summary = df_display.groupby("Cluster")[
        cluster_features
    ].mean()

    st.dataframe(cluster_summary.round(2))

    st.subheader("Late Delivery Percentage by Cluster")

    late_summary = (
        df_display.groupby("Cluster")["is_late"].mean() * 100
    )

    st.bar_chart(late_summary)

    st.dataframe(
        pd.DataFrame({
            "Late Delivery Percentage": late_summary.round(2),
            "Total Orders": df_display.groupby("Cluster").size()
        })
    )

    st.caption(
        "Cluster numbers are labels, not rankings. "
        "Clustering is recalculated from the uploaded project dataset."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.sidebar.markdown("---")
st.sidebar.caption("MBA Business Analytics | Olist ML Project")

