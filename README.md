# 💧 Water Quality Prediction and Analysis

### An AI/ML-Based Water Potability Prediction System

An interactive machine learning web application that analyzes water quality parameters and predicts whether water is **Potable** or **Non-Potable** based on historical water quality data.

## 🌐 Live Demo

https://niveditha-30-water-app-3frabx.streamlit.app/

## 📌 Project Overview

Water quality is an important factor in public health and environmental safety. This project uses Machine Learning algorithms to analyze different water quality parameters and predict water potability.

The application provides an interactive dashboard where users can explore datasets, visualize water quality information, compare machine learning models, and predict water potability using custom input values.

## 🎯 Objectives

- Analyze different water quality parameters.
- Identify missing values and understand the dataset.
- Visualize water quality information using charts.
- Develop machine learning models for water potability prediction.
- Compare model performance using evaluation metrics.
- Provide an interactive web application for predictions.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Web application development |
| Pandas | Data handling and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning algorithms |
| GitHub | Source code management |
| Streamlit Community Cloud | Website deployment |

## 🤖 Machine Learning Algorithms

Three machine learning algorithms are implemented:

1. **Logistic Regression** – Used for binary classification.
2. **Decision Tree Classifier** – Predicts outcomes using decision rules.
3. **Random Forest Classifier** – Combines multiple decision trees for prediction.

## 📊 Dataset Description

The project uses the Water Potability Dataset (`water_potability.csv`).

It contains 3,276 records and 10 columns, including nine water quality parameters and one target variable.

| Parameter | Description |
|---|---|
| pH | Acidity or alkalinity of water |
| Hardness | Calcium and magnesium concentration indicator |
| Solids | Total dissolved solids |
| Chloramines | Chloramine concentration |
| Sulfate | Sulfate concentration |
| Conductivity | Electrical conductivity |
| Organic Carbon | Organic carbon concentration |
| Trihalomethanes | Trihalomethane concentration |
| Turbidity | Water clarity measurement |
| Potability | Water potability classification |

**Target Values:**
- `0` – Non-Potable
- `1` – Potable

## ⚙️ Project Workflow

1. Dataset collection and loading.
2. Data exploration and analysis.
3. Handling missing values using median imputation.
4. Data preprocessing and feature scaling where required.
5. Splitting data into training and testing sets.
6. Training three machine learning algorithms.
7. Evaluating models using performance metrics.
8. Predicting water potability using user inputs.
9. Deploying the application online.

## 📈 Model Evaluation

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report

The application displays model comparison results and Random Forest feature importance.

## 🖥️ Application Features

- Interactive home dashboard.
- Dataset preview and statistical analysis.
- Missing value analysis.
- Water quality visualizations.
- Machine learning model comparison.
- Confusion matrix and classification report.
- User input-based water potability prediction.

## 📂 Project Structure

```text
Water-Quality-Prediction/
│
├── app.py
├── requirements.txt
├── water_potability.csv
└── README.md
```

## 🚀 Run the Project Locally

**Step 1: Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_LINK
```

**Step 2: Open the project folder**

```bash
cd Water-Quality-Prediction
```

**Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Run the application**

```bash
streamlit run app.py
```

The application will open in your browser.

## ☁️ Deployment

The application is deployed using **Streamlit Community Cloud** and connected to the GitHub repository.

Live Application: [Open Project]([PASTE_YOUR_STREAMLIT_WEBSITE_LINK_HERE](https://niveditha-30-water-app-3frabx.streamlit.app/))

## 🔮 Future Scope

- Integration with real-time IoT water quality sensors.
- Addition of more water quality parameters.
- Improved prediction accuracy using advanced ML algorithms.
- Mobile-friendly application improvements.
- Real-time water quality monitoring and alerts.

## ⚠️ Disclaimer

This application is developed for educational purposes. Machine learning predictions are estimates based on the available dataset and should not be considered a substitute for certified laboratory water quality testing.

---

### ⭐ If you find this project useful, consider giving this repository a star!

**Developed using Python and Machine Learning.**
