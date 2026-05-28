import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# ============================================
# PAGE CONFIGURATION
# ============================================

st.set_page_config(
    page_title="Turbofan Predictive Maintenance",
    layout="wide"
)

# ============================================
# TITLE
# ============================================

st.title("✈️ Turbofan Engine Predictive Maintenance System")

st.markdown("""
This AI system predicts the Remaining Useful Life (RUL)
of turbofan engines using Machine Learning and Deep Learning.
""")

# ============================================
# SIDEBAR NAVIGATION
# ============================================

st.sidebar.title("Navigation")

section = st.sidebar.radio(
    "Go To",
    [
        "Project Overview",
        "Dataset Insights",
        "Model Performance",
        "Live Prediction"
    ]
)

# ============================================
# LOAD MODEL
# ============================================

BASE_DIR = os.path.dirname(
    os.path.dirname(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    'models',
    'xgboost_rul_model.pkl'
)

model = joblib.load(MODEL_PATH)

# ============================================
# PROJECT OVERVIEW
# ============================================

if section == "Project Overview":

    st.header("📘 Project Overview")

    st.markdown("""
    ## Predictive Maintenance for Turbofan Engines

    This project predicts the Remaining Useful Life (RUL)
    of aircraft turbofan engines using Machine Learning
    and Deep Learning techniques.

    ### 🔥 Models Implemented
    - Linear Regression
    - Random Forest
    - XGBoost
    - LSTM Deep Learning

    ### ⚙️ Technologies Used
    - Python
    - Scikit-learn
    - TensorFlow
    - XGBoost
    - Streamlit
    - Pandas
    - Seaborn

    ### 🎯 Objective
    Predict engine degradation before failure
    to reduce maintenance cost and avoid
    unexpected breakdowns.

    ### 📊 Dataset
    NASA Turbofan Engine Degradation Simulation Dataset
    """)

# ============================================
# DATASET INSIGHTS
# ============================================

elif section == "Dataset Insights":

    st.header("📊 Dataset Insights")

    DATA_PATH = os.path.join(
        BASE_DIR,
        'data',
        'processed_train_FD001.csv'
    )

    train_df = pd.read_csv(DATA_PATH)

    # Metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Records",
            train_df.shape[0]
        )

    with col2:
        st.metric(
            "Total Features",
            train_df.shape[1]
        )

    with col3:
        st.metric(
            "Unique Engines",
            train_df['unit_number'].nunique()
        )

    st.subheader("Dataset Preview")

    st.dataframe(train_df.head())

    # RUL Distribution
    st.subheader("RUL Distribution")

    fig, ax = plt.subplots(figsize=(10,5))

    sns.histplot(
        train_df['RUL'],
        bins=50,
        kde=True,
        ax=ax
    )

    ax.set_title("Remaining Useful Life Distribution")

    st.pyplot(fig)

    # Sensor Trend
    st.subheader("Sensor Trend Example")

    engine_1 = train_df[
        train_df['unit_number'] == 1
    ]

    fig2, ax2 = plt.subplots(figsize=(12,5))

    ax2.plot(
        engine_1['time_in_cycles'],
        engine_1['sensor_2']
    )

    ax2.set_title("Sensor 2 Degradation Trend")

    ax2.set_xlabel("Cycles")
    ax2.set_ylabel("Sensor Value")

    st.pyplot(fig2)

# ============================================
# MODEL PERFORMANCE
# ============================================

elif section == "Model Performance":

    st.header("📈 Model Performance Comparison")

    # Replace with your actual values
    comparison_df = pd.DataFrame({

        'Model': [
            'Linear Regression',
            'Random Forest',
            'XGBoost',
            'LSTM'
        ],

        'MAE': [
            15.32,
            9.12,
            7.95,
            8.40
        ],

        'RMSE': [
            21.45,
            13.88,
            11.24,
            12.10
        ],

        'R2 Score': [
            0.72,
            0.89,
            0.93,
            0.91
        ]
    })

    st.dataframe(comparison_df)

    # RMSE Comparison
    st.subheader("RMSE Comparison")

    fig3, ax3 = plt.subplots(figsize=(10,5))

    sns.barplot(
        data=comparison_df,
        x='Model',
        y='RMSE',
        ax=ax3
    )

    ax3.set_title("Model RMSE Comparison")

    st.pyplot(fig3)

    # R2 Score Comparison
    st.subheader("R2 Score Comparison")

    fig4, ax4 = plt.subplots(figsize=(10,5))

    sns.barplot(
        data=comparison_df,
        x='Model',
        y='R2 Score',
        ax=ax4
    )

    ax4.set_title("Model R2 Score Comparison")

    st.pyplot(fig4)

# ============================================
# LIVE PREDICTION
# ============================================

elif section == "Live Prediction":

    st.header("🤖 Live Engine Prediction")

    uploaded_file = st.file_uploader(
        "Upload Engine Sensor CSV File",
        type=['csv']
    )

    if uploaded_file is not None:

        data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Sensor Data")

        st.dataframe(data.head())

        try:

            prediction = model.predict(data)

            avg_prediction = prediction.mean()

            st.subheader("Predicted Remaining Useful Life")

            st.success(
                f"Estimated RUL: {avg_prediction:.2f} cycles"
            )

            # Risk Level
            if avg_prediction > 100:
                st.success("🟢 Engine Health: GOOD")

            elif avg_prediction > 50:
                st.warning("🟡 Engine Health: MODERATE")

            else:
                st.error("🔴 Engine Health: CRITICAL")

            # Prediction Distribution
            st.subheader("Prediction Trend")

            chart_data = pd.DataFrame({
                'Predicted RUL': prediction
            })

            st.line_chart(chart_data)

        except Exception as e:

            st.error(f"Prediction Error: {e}")

    else:

        st.info(
            "Please upload a CSV file containing sensor data."
        )
        