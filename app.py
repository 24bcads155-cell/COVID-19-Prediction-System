import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="COVID-19 Prediction System", page_icon="🦠", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("covid_19.csv")

@st.cache_resource
def load_model():
    return joblib.load("covid_model.pkl")

data = load_data()
bundle = load_model()
model = bundle["model"]
best_model_name = bundle["model_name"]
features = bundle["features"]

st.sidebar.title("🦠 COVID-19 Prediction")
page = st.sidebar.radio("Navigation", [
    "Home", "Dataset", "Data Analysis", "Model Evaluation", "Predict COVID Cases"
])

if page == "Home":
    st.title("🦠 COVID-19 Prediction System")
    st.subheader("Machine Learning Based COVID-19 Case Prediction")
    st.write("This educational system predicts COVID-19 cases using population, recovered cases, deaths and tests.")
    a, b, c, d = st.columns(4)
    a.metric("Dataset Records", len(data))
    b.metric("Features", len(features))
    c.metric("Algorithms", 5)
    d.metric("Best Model", best_model_name)
    st.markdown("### 🎯 Objective")
    st.write("Build a Machine Learning system that estimates COVID-19 cases from available COVID-related data.")
    st.markdown("### 🔄 Workflow")
    st.write("Dataset → Cleaning → EDA → Feature Selection → Train/Test Split → ML → Evaluation → Prediction")
    st.markdown("### 🤖 Algorithms")
    st.write("Linear Regression, Decision Tree, Random Forest, KNN and SVR")

elif page == "Dataset":
    st.title("📊 COVID-19 Dataset")
    st.dataframe(data, use_container_width=True)
    a, b, c = st.columns(3)
    a.metric("Rows", data.shape[0])
    b.metric("Columns", data.shape[1])
    c.metric("Missing Values", int(data.isnull().sum().sum()))
    st.subheader("📈 Statistical Summary")
    st.dataframe(data.describe(), use_container_width=True)

elif page == "Data Analysis":
    st.title("📈 Exploratory Data Analysis")

    st.subheader("COVID-19 Cases Distribution")
    fig, ax = plt.subplots()
    ax.hist(data["Cases"], bins=30)
    ax.set_xlabel("COVID-19 Cases")
    ax.set_ylabel("Frequency")
    st.pyplot(fig)

    st.subheader("Cases vs Population")
    fig, ax = plt.subplots()
    ax.scatter(data["population"], data["Cases"])
    ax.set_xlabel("Population")
    ax.set_ylabel("Cases")
    st.pyplot(fig)

    st.subheader("Cases vs Tests")
    fig, ax = plt.subplots()
    ax.scatter(data["Tests"], data["Cases"])
    ax.set_xlabel("Tests")
    ax.set_ylabel("Cases")
    st.pyplot(fig)

    st.subheader("Correlation Matrix")
    numeric_data = data.select_dtypes(include=np.number)
    correlation = numeric_data.corr()
    fig, ax = plt.subplots(figsize=(10, 6))
    image = ax.imshow(correlation, aspect="auto")
    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.columns)))
    ax.set_xticklabels(correlation.columns, rotation=45, ha="right")
    ax.set_yticklabels(correlation.columns)
    fig.colorbar(image, ax=ax)
    st.pyplot(fig)

elif page == "Model Evaluation":
    st.title("🤖 Model Evaluation")
    X = data[features]
    y = data["Cases"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    prediction = model.predict(X_test)
    mae = mean_absolute_error(y_test, prediction)
    rmse = np.sqrt(mean_squared_error(y_test, prediction))
    r2 = r2_score(y_test, prediction)

    a, b, c = st.columns(3)
    a.metric("MAE", f"{mae:,.2f}")
    b.metric("RMSE", f"{rmse:,.2f}")
    c.metric("R² Score", f"{r2:.4f}")
    st.success(f"🏆 Best Model: {best_model_name}")

    st.subheader("Model Comparison")
    results = pd.read_csv("covid_model_results.csv")
    st.dataframe(results, use_container_width=True)
    st.subheader("R² Score Comparison")
    st.bar_chart(results.set_index(results.columns[0])["R2 Score"])

elif page == "Predict COVID Cases":
    st.title("🎯 Predict COVID-19 Cases")
    st.write("Enter the values below to estimate COVID-19 cases.")

    a, b = st.columns(2)
    with a:
        population = st.number_input("👥 Population", min_value=0.0, value=1000000.0)
        recovered = st.number_input("💚 Recovered Cases", min_value=0.0, value=50000.0)
    with b:
        deaths = st.number_input("⚠️ Deaths", min_value=0.0, value=1000.0)
        tests = st.number_input("🧪 COVID Tests", min_value=0.0, value=100000.0)

    input_data = pd.DataFrame([{
        "population": population,
        "Recovered": recovered,
        "Deaths": deaths,
        "Tests": tests
    }])

    st.dataframe(input_data, use_container_width=True)

    if st.button("🦠 Predict COVID Cases", type="primary", use_container_width=True):
        prediction = max(0, model.predict(input_data)[0])
        st.success(f"🦠 Predicted COVID-19 Cases: {prediction:,.0f}")
        st.metric("Predicted Cases", f"{prediction:,.0f}")

st.divider()
st.caption("COVID-19 Prediction System | Machine Learning | Streamlit")
