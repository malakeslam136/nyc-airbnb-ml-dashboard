import glob
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

st.set_page_config(
    page_title="NYC Airbnb Analytics & ML Predictor",
    page_icon="🏙️",
    layout="wide"
)

st.markdown("""
    <style>
    div[data-testid="stMetric"] {
        background-color: #161b22;
        padding: 16px 20px;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.15);
        border: 1px solid #30363d;
    }
    div[data-testid="stMetricLabel"] {
        color: #9ca3af !important;
        font-size: 0.95rem;
    }
    div[data-testid="stMetricValue"] {
        color: #f9fafb !important;
    }
    </style>
""", unsafe_allow_html=True)

def find_image(prefix):
    matches = glob.glob(f"{prefix}*")
    return matches[0] if matches else None

@st.cache_data
def load_data():
    return pd.read_csv("cleaned_airbnb.csv")

@st.cache_resource
def load_models():
    reg_model = joblib.load("linear_reg_model.pkl")
    clf_model = joblib.load("classification_model.pkl")
    scaler = joblib.load("regression_scaler.pkl")
    columns = joblib.load("regression_columns.pkl")
    return reg_model, clf_model, scaler, columns

df = load_data()
reg_model, clf_model, scaler, feature_columns = load_models()

st.title("🏙️ NYC Airbnb Data Mining & Machine Learning Platform")
st.markdown("Interactive exploratory analysis, live price estimation, and demand classification powered by **Linear Regression** and **SVM (RBF Kernel)**.")
st.divider()

tab1, tab2, tab3 = st.tabs([
    "📊 Exploratory Data Analysis",
    "🤖 Live ML Predictor",
    "📈 Model Evaluation & Metrics"
])

with tab1:
    st.sidebar.header("🔍 Dashboard Filters")
    selected_boroughs = st.sidebar.multiselect(
        "Select Neighbourhood Group:",
        options=df["neighbourhood_group"].unique(),
        default=df["neighbourhood_group"].unique()
    )
    selected_rooms = st.sidebar.multiselect(
        "Select Room Type:",
        options=df["room_type"].unique(),
        default=df["room_type"].unique()
    )

    filtered_df = df[
        (df["neighbourhood_group"].isin(selected_boroughs)) &
        (df["room_type"].isin(selected_rooms))
    ]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Listings", f"{len(filtered_df):,}")
    col2.metric("Average Price", f"${filtered_df['price'].mean():.2f}")
    col3.metric("Median Price", f"${filtered_df['price'].median():.2f}")
    col4.metric("Avg Availability (Days)", f"{filtered_df['availability_365'].mean():.0f}")

    st.markdown("### Market Insights & Spatial Distribution")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        fig_box = px.box(
            filtered_df,
            x="neighbourhood_group",
            y="price",
            color="neighbourhood_group",
            title="Price Distribution by Borough",
            labels={"neighbourhood_group": "Borough", "price": "Price ($)"},
            template="plotly_dark"
        )
        fig_box.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_box, use_container_width=True)

    with chart_col2:
        avg_room = filtered_df.groupby("room_type", as_index=False)["price"].mean()
        fig_bar = px.bar(
            avg_room,
            x="room_type",
            y="price",
            color="room_type",
            text_auto=".2f",
            title="Average Nightly Price by Room Type",
            labels={"room_type": "Room Type", "price": "Average Price ($)"},
            template="plotly_dark"
        )
        fig_bar.update_layout(showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("### Geographic Price Map (Sampled 3,000 Listings)")
    map_sample = filtered_df.sample(min(3000, len(filtered_df)), random_state=42) if len(filtered_df) > 0 else filtered_df
    if len(map_sample) > 0:
        fig_map = px.scatter(
            map_sample,
            x="longitude",
            y="latitude",
            color="neighbourhood_group",
            size="price",
            size_max=14,
            opacity=0.75,
            labels={"longitude": "Longitude", "latitude": "Latitude", "neighbourhood_group": "Borough", "price": "Price ($)"},
            hover_data=["neighbourhood", "room_type", "price"],
            template="plotly_dark"
        )
        fig_map.update_layout(
            height=520,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#161b22",
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=False, scaleanchor="x", scaleratio=1)
        )
        st.plotly_chart(fig_map, use_container_width=True)

with tab2:
    st.subheader("Predict Nightly Listing Price & Demand Status")
    st.markdown("Enter property specifications below to run real-time inference using our trained models.")

    with st.form("prediction_form"):
        f_col1, f_col2, f_col3 = st.columns(3)

        with f_col1:
            borough = st.selectbox("Neighbourhood Group (Borough)", sorted(df["neighbourhood_group"].unique()))
            room_type = st.selectbox("Room Type", sorted(df["room_type"].unique()))
            minimum_nights = st.number_input("Minimum Nights", min_value=1, max_value=365, value=3)

        with f_col2:
            latitude = st.number_input("Latitude", min_value=40.40, max_value=40.95, value=40.75, format="%.5f")
            longitude = st.number_input("Longitude", min_value=-74.30, max_value=-73.70, value=-73.98, format="%.5f")
            availability_365 = st.slider("Availability (Days/Year)", min_value=0, max_value=365, value=180)

        with f_col3:
            number_of_reviews = st.number_input("Total Number of Reviews", min_value=0, max_value=1000, value=25)
            reviews_per_month = st.number_input("Reviews per Month", min_value=0.0, max_value=60.0, value=1.5, step=0.1)
            host_listings = st.number_input("Host Total Listings Count", min_value=1, max_value=500, value=2)

        submitted = st.form_submit_button("🚀 Run Predictions", use_container_width=True)

    if submitted:
        input_data = {
            "latitude": latitude,
            "longitude": longitude,
            "minimum_nights": minimum_nights,
            "number_of_reviews": number_of_reviews,
            "reviews_per_month": reviews_per_month,
            "calculated_host_listings_count": host_listings,
            "availability_365": availability_365,
            f"neighbourhood_group_{borough}": 1,
            f"room_type_{room_type}": 1
        }

        input_df = pd.DataFrame([input_data])
        input_df = input_df.reindex(columns=feature_columns, fill_value=0)
        input_scaled = scaler.transform(input_df)

        pred_log_price = reg_model.predict(input_scaled)[0]
        pred_price = np.expm1(pred_log_price)

        pred_demand = clf_model.predict(input_scaled)[0]
        pred_prob = clf_model.predict_proba(input_scaled)[0][1]

        st.divider()
        res_col1, res_col2 = st.columns(2)

        with res_col1:
            st.metric(
                label="💰 Estimated Nightly Price (Linear Regression)",
                value=f"${pred_price:.2f} / night"
            )

        with res_col2:
            demand_label = "🔥 High Demand Listing" if pred_demand == 1 else "💤 Standard / Low Demand"
            st.metric(
                label="📊 Demand Classification (SVM RBF)",
                value=demand_label,
                delta=f"{pred_prob * 100:.1f}% High-Demand Probability"
            )

with tab3:
    st.subheader("1. Classification Models Comparison (Target: is_high_demand)")
    clf_metrics_df = pd.DataFrame({
        "Model": ["SVM (RBF Kernel)", "SVM (Linear Kernel)", "Logistic Regression"],
        "Accuracy": [0.9327, 0.9026, 0.8870],
        "Precision": [0.9283, 0.9091, 0.9096],
        "Recall": [0.9085, 0.8512, 0.8090],
        "F1-Score": [0.9183, 0.8792, 0.8564],
        "ROC-AUC": [0.9867, 0.9643, 0.9569]
    })
    st.dataframe(clf_metrics_df, use_container_width=True, hide_index=True)

    st.subheader("2. Regression Model Performance (Target: log_price -> USD)")
    reg_col1, reg_col2, reg_col3, reg_col4 = st.columns(4)
    reg_col1.metric("MAE ($)", "$48.39")
    reg_col2.metric("RMSE ($)", "$84.04")
    reg_col3.metric("MSE", "7,063.32")
    reg_col4.metric("R² Score", "0.3509")

    st.divider()
    st.subheader("3. Data Preprocessing & Normalization Summary")
    eda_img = find_image("eda_summary")
    if eda_img:
        st.image(eda_img, caption="Price Distribution Before & After Log Transformation", use_container_width=True)
    else:
        st.info("Place 'eda_summary' image in the app directory to display the preprocessing chart.")

    st.subheader("4. Classification Confusion Matrices & ROC-AUC Curve")
    c_col1, c_col2 = st.columns(2)
    with c_col1:
        cm_img = find_image("confusion_matrices")
        if cm_img:
            st.image(cm_img, caption="Confusion Matrices Comparison", use_container_width=True)
        else:
            st.info("Place 'confusion_matrices' image in the app directory.")
    with c_col2:
        roc_img = find_image("roc_auc_curve")
        if roc_img:
            st.image(roc_img, caption="ROC-AUC Curve Comparison", use_container_width=True)
        else:
            st.info("Place 'roc_auc_curve' image in the app directory.")