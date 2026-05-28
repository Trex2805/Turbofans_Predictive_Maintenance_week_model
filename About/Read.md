# ✈️ Turbofan Engine Predictive Maintenance System

## 🚀 Overview

This project is an end-to-end AI-powered predictive maintenance system developed for turbofan engine Remaining Useful Life (RUL) prediction using Machine Learning and Deep Learning techniques.

The system analyzes multivariate sensor time-series data from aircraft engines and predicts how many operational cycles remain before engine failure.

The project uses the NASA Turbofan Engine Degradation Simulation Dataset and implements:

* Linear Regression
* Random Forest
* XGBoost
* LSTM Deep Learning
* Streamlit Deployment Dashboard

---

# 🧠 Problem Statement

Aircraft engines degrade over time due to wear, operational stress, and environmental conditions.

Unexpected engine failure can lead to:

* Massive maintenance costs
* Operational downtime
* Safety risks
* Mission failures

This project aims to build an AI system capable of predicting engine degradation before failure occurs.

---

# 📊 Dataset Information

Dataset Used:
NASA Turbofan Engine Degradation Simulation Dataset

Dataset Characteristics:

* Multivariate time-series data
* Multiple engine operating conditions
* Sensor degradation patterns
* Simulated failure progression

Dataset Files Used:

* train_FD001.txt
* test_FD001.txt
* RUL_FD001.txt

Features Include:

* Operational settings
* Sensor measurements
* Engine cycles
* Remaining Useful Life (RUL)
 
 
 Dataset link:-  https://drive.google.com/file/d/1dgWM0KKOnoN9kVObbA-GahsgXPJBCT4c/view?usp=sharing 
---

# ⚙️ Technologies Used

| Category          | Technologies        |
| ----------------- | ------------------- |
| Programming       | Python              |
| Data Processing   | Pandas, NumPy       |
| Visualization     | Matplotlib, Seaborn |
| Machine Learning  | Scikit-learn        |
| Deep Learning     | TensorFlow, Keras   |
| Boosting          | XGBoost             |
| Deployment        | Streamlit           |
| Model Persistence | Joblib              |

---

# 🏗️ Project Architecture

```text
Raw Sensor Data
        ↓
Data Cleaning & Preprocessing
        ↓
Feature Engineering
        ↓
RUL Calculation
        ↓
Model Training
 ├── Linear Regression
 ├── Random Forest
 ├── XGBoost
 └── LSTM Deep Learning
        ↓
Model Evaluation
        ↓
Streamlit Deployment Dashboard
```

---

# 📁 Project Structure

```text
Turbofan_Predictive_Maintenance/
│
├── app/
│   └── app.py
│
├── data/
│   ├── train_FD001.txt
│   ├── test_FD001.txt
│   ├── processed_train_FD001.csv
│
├── models/
│   ├── random_forest_rul_model.pkl
│   ├── xgboost_rul_model.pkl
│   ├── lstm_rul_model.h5
│   └── model_results.csv
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 03_model_training.ipynb
│   ├── 04_xgboost.ipynb
│   └── 05_lstm.ipynb
│
├── visuals/
│
├── requirements.txt
│
└── README.md
```

---

# 🔍 Exploratory Data Analysis

Performed:

* Sensor trend analysis
* Remaining Useful Life distribution analysis
* Correlation analysis
* Feature importance analysis
* Rolling mean degradation analysis

Visualizations Included:

* Sensor degradation plots
* Correlation heatmaps
* Feature importance graphs
* Residual analysis
* Model comparison charts

---

# 🛠️ Feature Engineering

Advanced preprocessing pipeline implemented:

* Sensor normalization using MinMaxScaler
* Rolling mean degradation features
* Feature selection
* Time-series sequence generation for LSTM
* Remaining Useful Life calculation

---

# 🤖 Models Implemented

## 1️⃣ Linear Regression

Baseline regression model used for benchmarking.

### Purpose

* Initial performance benchmark
* Validate preprocessing pipeline

---

## 2️⃣ Random Forest Regressor

Ensemble learning model capable of handling nonlinear degradation patterns.

### Advantages

* Robust against noise
* Handles nonlinear relationships
* Feature importance extraction

---

## 3️⃣ XGBoost Regressor

Gradient boosting model used for high-performance predictive maintenance.

### Advantages

* High predictive accuracy
* Efficient learning
* Strong handling of complex degradation signals

---

## 4️⃣ LSTM Deep Learning

Sequence-aware neural network designed for time-series learning.

### Advantages

* Learns temporal dependencies
* Understands degradation progression
* Uses historical sensor memory

---

# 📈 Model Performance

| Model             | MAE   | RMSE  | R² Score |
| ----------------- | ----- | ----- | -------- |
| Linear Regression | 15.32 | 21.45 | 0.72     |
| Random Forest     | 9.12  | 13.88 | 0.89     |
| XGBoost           | 7.95  | 11.24 | 0.93     |
| LSTM              | 8.40  | 12.10 | 0.91     |

> Replace these values with your actual project outputs.

---

# 📊 Dashboard Features

The Streamlit dashboard includes:

✅ Project overview

✅ Dataset analytics

✅ Sensor trend visualization

✅ Model comparison charts

✅ Live RUL prediction

✅ Engine health monitoring

✅ Prediction visualization

---

# 💻 Streamlit Deployment

## Run Locally

### 1️⃣ Clone Repository

```bash
git clone <your-repository-link>
```

### 2️⃣ Navigate To Project

```bash
cd Turbofan_Predictive_Maintenance
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run Streamlit App

```bash
streamlit run app/app.py
```

---

# 📷 Recommended Screenshots For README

Add screenshots of:

* Dashboard homepage
* Dataset insights page
* Model comparison page
* Live prediction interface
* Sensor trend visualization
* Prediction output

Store screenshots inside:

```text
visuals/
```

---

# 🎯 Key Learning Outcomes

This project demonstrates:

* Predictive maintenance systems
* Industrial AI workflows
* Time-series analysis
* Machine learning pipelines
* Deep learning with LSTM
* Feature engineering
* Model deployment
* Explainable AI
* Streamlit application development

---

# 🧠 Future Improvements

Possible future enhancements:

* SHAP explainability integration
* Real-time sensor streaming
* Cloud deployment
* GPU optimization
* Advanced sequence transformers
* Attention-based architectures
* MLOps pipeline integration

---

# 👨‍💻 Author

Developed as part of a Machine Learning Internship Project.

---

# ⭐ Conclusion

This project successfully builds a complete industrial predictive maintenance pipeline using Machine Learning and Deep Learning techniques.

The system demonstrates how AI can proactively predict engine failures and improve operational reliability using sensor-based analytics.
