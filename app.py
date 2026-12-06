
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

st.set_page_config(
    page_title="Water Quality Prediction",
    page_icon="💧",
    layout="wide"
)

st.title("💧 Water Quality Prediction and Analysis")
st.write(
    "An AI/ML project that analyzes water-quality parameters "
    "and predicts whether water is potable or non-potable."
)

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("water_potability.csv")

try:
    df = load_data()
except Exception:
    st.error("Dataset not found. Upload water_potability.csv into the same GitHub repository as app.py.")
    st.stop()

required_columns = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes",
    "Turbidity", "Potability"
]

if not all(col in df.columns for col in required_columns):
    st.error("The CSV does not contain the expected water-quality columns.")
    st.stop()

features = required_columns[:-1]
X = df[features]
y = df["Potability"]

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select a section",
    [
        "Home",
        "Dataset Analysis",
        "Data Visualization",
        "Model Training",
        "Water Prediction"
    ]
)

# Train models
@st.cache_resource
def train_models():
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000))
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(
                max_depth=8,
                random_state=42
            ))
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=150,
                random_state=42,
                class_weight="balanced"
            ))
        ])
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "f1": f1_score(
                y_test, predictions, zero_division=0
            ),
            "confusion": confusion_matrix(y_test, predictions),
            "predictions": predictions
        }

    return results, X_test, y_test

results, X_test, y_test = train_models()

# Home
if page == "Home":
    st.header("Project Overview")
    st.write("""
    This project uses machine-learning algorithms to predict water
    potability based on nine water-quality parameters.

    **Potability classes:**
    - 0 – Non-potable water
    - 1 – Potable water

    **Algorithms used:**
    1. Logistic Regression
    2. Decision Tree
    3. Random Forest
    """)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records", len(df))
    c2.metric("Water Parameters", len(features))
    c3.metric("ML Algorithms", 3)

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.info(
        "This application is an educational prediction tool. "
        "It cannot replace certified laboratory water testing."
    )

# Dataset Analysis
elif page == "Dataset Analysis":
    st.header("Dataset Analysis")

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Missing Values")
    missing = df.isnull().sum().reset_index()
    missing.columns = ["Parameter", "Missing Count"]
    st.dataframe(missing, use_container_width=True)

    st.subheader("Potability Distribution")
    st.bar_chart(df["Potability"].value_counts().sort_index())

    st.subheader("Dataset Information")
    st.write("0 = Non-potable")
    st.write("1 = Potable")

# Data Visualization
elif page == "Data Visualization":
    st.header("Data Visualization")

    st.subheader("Potability Distribution")
    st.bar_chart(df["Potability"].value_counts().sort_index())

    selected_feature = st.selectbox(
        "Select a water-quality parameter",
        features
    )

    st.subheader(f"{selected_feature} Distribution")
    st.line_chart(df[selected_feature].dropna().reset_index(drop=True))

    st.subheader("Average Parameter Values by Potability")
    st.bar_chart(df.groupby("Potability")[features].mean())

    st.subheader("Correlation Matrix")
    st.dataframe(df[required_columns].corr(), use_container_width=True)

# Model Training
elif page == "Model Training":
    st.header("Machine Learning Model Performance")

    comparison = pd.DataFrame({
        name: {
            "Accuracy": result["accuracy"],
            "Precision": result["precision"],
            "Recall": result["recall"],
            "F1 Score": result["f1"]
        }
        for name, result in results.items()
    }).T

    st.subheader("Model Comparison")
    st.dataframe(
        (comparison * 100).round(2),
        use_container_width=True
    )

    st.bar_chart(comparison["Accuracy"])

    selected_model = st.selectbox(
        "Select model for detailed evaluation",
        list(results.keys())
    )

    result = results[selected_model]

    st.subheader(selected_model)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{result['accuracy'] * 100:.2f}%")
    c2.metric("Precision", f"{result['precision'] * 100:.2f}%")
    c3.metric("Recall", f"{result['recall'] * 100:.2f}%")
    c4.metric("F1 Score", f"{result['f1'] * 100:.2f}%")

    st.subheader("Confusion Matrix")
    st.dataframe(
        pd.DataFrame(
            result["confusion"],
            index=["Actual Non-potable", "Actual Potable"],
            columns=["Predicted Non-potable", "Predicted Potable"]
        ),
        use_container_width=True
    )

    st.subheader("Classification Report")
    st.text(
        classification_report(
            y_test,
            result["predictions"],
            zero_division=0
        )
    )

    if selected_model == "Random Forest":
        forest = result["model"].named_steps["model"]
        importance = pd.Series(
            forest.feature_importances_,
            index=features
        ).sort_values(ascending=False)

        st.subheader("Random Forest Feature Importance")
        st.bar_chart(importance)

# Water Prediction
elif page == "Water Prediction":
    st.header("Predict Water Potability")
    st.write("Enter the water-quality measurements below.")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            ph = st.number_input("pH", 0.0, 14.0, 7.0)
            hardness = st.number_input("Hardness", 0.0, 1000.0, 200.0)
            solids = st.number_input("Solids", 0.0, 100000.0, 20000.0)
            chloramines = st.number_input("Chloramines", 0.0, 20.0, 7.0)
            sulfate = st.number_input("Sulfate", 0.0, 1000.0, 300.0)

        with col2:
            conductivity = st.number_input(
                "Conductivity", 0.0, 2000.0, 400.0
            )
            organic_carbon = st.number_input(
                "Organic Carbon", 0.0, 50.0, 10.0
            )
            trihalomethanes = st.number_input(
                "Trihalomethanes", 0.0, 200.0, 60.0
            )
            turbidity = st.number_input(
                "Turbidity", 0.0, 20.0, 4.0
            )

        selected_model_name = st.selectbox(
            "Choose Prediction Model",
            list(results.keys())
        )

        submitted = st.form_submit_button("Predict Water Quality")

    if submitted:
        input_data = pd.DataFrame([[
            ph, hardness, solids, chloramines, sulfate,
            conductivity, organic_carbon, trihalomethanes, turbidity
        ]], columns=features)

        model = results[selected_model_name]["model"]
        prediction = int(model.predict(input_data)[0])

        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("Prediction: POTABLE WATER")
        else:
            st.warning("Prediction: NON-POTABLE WATER")

        st.write("Selected model:", selected_model_name)
        st.caption(
            "This is a machine-learning estimate based on the dataset, "
            "not a safety certification. Use laboratory testing before "
            "making drinking-water decisions."
        )

st.sidebar.markdown("---")
st.sidebar.caption("Water Quality Prediction | AI/ML Internship Project")
