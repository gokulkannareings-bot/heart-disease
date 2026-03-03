import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(page_title="Heart Disease ML Dashboard", layout="wide")

st.title("❤️ Heart Disease Prediction - All Models Dashboard")

# -------------------------
# LOAD DATA
# -------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\Users\Dell Precision\Downloads\heart (2).csv")
    return df

df = load_data()

st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# -------------------------
# VISUALIZATION
# -------------------------
st.subheader("Target Distribution")
fig1, ax1 = plt.subplots()
sns.countplot(x="target", data=df, ax=ax1)
st.pyplot(fig1)

# -------------------------
# PREPARE DATA
# -------------------------
X = df.drop("target", axis=1)
y = df["target"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# -------------------------
# ALL MODELS
# -------------------------
models = {
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier()
}

accuracy_results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy_results[name] = accuracy_score(y_test, y_pred)

# -------------------------
# ACCURACY COMPARISON
# -------------------------
st.subheader("📈 Model Accuracy Comparison")

acc_df = pd.DataFrame(list(accuracy_results.items()), columns=["Model", "Accuracy"])
st.dataframe(acc_df)

fig2, ax2 = plt.subplots()
sns.barplot(x="Accuracy", y="Model", data=acc_df, ax=ax2)
st.pyplot(fig2)

# Best Model
best_model_name = max(accuracy_results, key=accuracy_results.get)
st.success(f"🏆 Best Performing Model: {best_model_name}")

# -------------------------
# MODEL SELECTION
# -------------------------
selected_model_name = st.selectbox("Select Model for Prediction", list(models.keys()))
selected_model = models[selected_model_name]

selected_model.fit(X_train, y_train)

# -------------------------
# CONFUSION MATRIX
# -------------------------
st.subheader("Confusion Matrix")

y_pred_selected = selected_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_selected)

fig3, ax3 = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax3)
st.pyplot(fig3)

# -------------------------
# USER INPUT SECTION
# -------------------------
st.subheader("🩺 Patient Details")

user_input = []

for column in X.columns:
    value = st.number_input(
        f"Enter {column}",
        float(df[column].min()),
        float(df[column].max()),
        float(df[column].mean())
    )
    user_input.append(value)

if st.button("Predict"):
    user_scaled = scaler.transform([user_input])
    prediction = selected_model.predict(user_scaled)

    if prediction[0] == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")