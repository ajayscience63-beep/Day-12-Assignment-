import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

st.set_page_config(page_title="Diabetes Decision Tree", page_icon="🩺", layout="wide")
st.title("🩺 Diabetes Classification - Decision Tree")
st.caption("Name: AJAY.S | Register Number: RCAS2025BAI224")
st.warning("Classroom demo using synthetic data. Not for medical diagnosis or decisions.")

CSV_NAME = "diabetes_classification_100_records.csv"


@st.cache_data
def load_data(path):
    return pd.read_csv(path)


# Load dataset from the repo, or let the user upload it
if os.path.exists(CSV_NAME):
    df = load_data(CSV_NAME)
else:
    uploaded = st.file_uploader(f"Upload {CSV_NAME}", type="csv")
    if uploaded is None:
        st.info("Dataset not found in the repo. Please upload the CSV to continue.")
        st.stop()
    df = pd.read_csv(uploaded)

# Train model (same settings as the notebook)
X = df.drop("Outcome", axis=1)
y = df["Outcome"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Data", "📈 Performance", "🌳 Decision Tree", "🔮 Predict"]
)

with tab1:
    st.subheader("Dataset preview")
    st.dataframe(df.head(), use_container_width=True)
    st.write(f"Rows: {df.shape[0]} | Columns: {df.shape[1]}")
    st.write(df.describe())
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots()
        sns.countplot(x="Outcome", data=df, ax=ax)
        ax.set_title("Class distribution")
        st.pyplot(fig)
    with c2:
        fig, ax = plt.subplots()
        sns.heatmap(df.corr(), annot=True, cmap="coolwarm", ax=ax, fmt=".2f")
        ax.set_title("Correlation heatmap")
        st.pyplot(fig)

with tab2:
    st.subheader("Evaluation metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2f}")
    m2.metric("Precision", f"{precision_score(y_test, y_pred, zero_division=0):.2f}")
    m3.metric("Recall", f"{recall_score(y_test, y_pred, zero_division=0):.2f}")
    m4.metric("F1-score", f"{f1_score(y_test, y_pred, zero_division=0):.2f}")

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="coolwarm",
                xticklabels=["No Diabetes", "Diabetes"],
                yticklabels=["No Diabetes", "Diabetes"], ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

with tab3:
    st.subheader("Trained decision tree (max_depth=4)")
    fig, ax = plt.subplots(figsize=(18, 10))
    plot_tree(model, feature_names=X.columns, class_names=["No Diabetes", "Diabetes"],
              filled=True, ax=ax)
    st.pyplot(fig)

with tab4:
    st.subheader("Predict for a new patient")
    c1, c2 = st.columns(2)
    with c1:
        preg = st.number_input("Pregnancies", 0, 20, 2)
        glucose = st.number_input("Glucose", 0, 300, 125)
        bp = st.number_input("BloodPressure", 0, 200, 74)
        skin = st.number_input("SkinThickness", 0, 100, 25)
    with c2:
        insulin = st.number_input("Insulin", 0, 900, 90)
        bmi = st.number_input("BMI", 0.0, 70.0, 28.5)
        dpf = st.number_input("DiabetesPedigreeFunction", 0.0, 3.0, 0.35)
        age = st.number_input("Age", 1, 120, 35)

    if st.button("Predict"):
        new_patient = pd.DataFrame({
            "Pregnancies": [preg], "Glucose": [glucose], "BloodPressure": [bp],
            "SkinThickness": [skin], "Insulin": [insulin], "BMI": [bmi],
            "DiabetesPedigreeFunction": [dpf], "Age": [age],
        })
        pred = model.predict(new_patient)[0]
        if pred == 1:
            st.error("Prediction: Diabetes (class 1)")
        else:
            st.success("Prediction: No Diabetes (class 0)")
        st.caption("This is only a model demonstration, not a health assessment.")