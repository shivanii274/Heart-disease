import streamlit as st
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt

# Load model
with open("C:/Users/jyoti/OneDrive/Desktop/Heartdiseaseprediction/model/heart_model.pkl", "rb") as f:
    model = pickle.load(f)

# --- Page Config ---
st.set_page_config(page_title="Heart Disease Predictor", layout="centered")

# --- Header ---
st.markdown(
    "<h1 style='text-align: center; color: red;'>❤️ Heart Disease Prediction</h1>",
    unsafe_allow_html=True,
)
st.markdown("<p style='text-align: center;'>Enter your health details to estimate your risk.</p>", unsafe_allow_html=True)
st.divider()

# --- Inputs --- 
st.subheader("📝 Input Your Health Information")
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 100, 45)
    cp = st.selectbox("Chest Pain Type (0–3)", [0, 1, 2, 3])
    thalach = st.number_input("Max Heart Rate Achieved", 70, 220, 150)

with col2:
    sex = st.selectbox("Sex", ["Male", "Female"])
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 90, 200, 120)
    chol = st.number_input("Serum Cholesterol (mg/dl)", 100, 600, 200)

# Convert categorical input
sex = 1 if sex == "Male" else 0

# Prepare input for prediction
input_data = np.array([[age, sex, cp, trestbps, chol, thalach]])

# --- Prediction ---
if st.button("🔍 Predict Risk"):
    prediction = model.predict(input_data)
    prob = model.predict_proba(input_data)[0][1]

    st.divider()
    st.subheader("📊 Prediction Result")

    if prediction[0] == 1:
        st.error(f"⚠️ **High risk of heart disease**\n\nProbability: **{prob:.2%}**")
    else:
        st.success(f"✅ **Low risk of heart disease**\n\nProbability: **{prob:.2%}**")

    # Show probability bar chart
    st.markdown("### 🔬 Probability Chart")
    fig, ax = plt.subplots()
    ax.bar(["No Disease", "Disease"], model.predict_proba(input_data)[0], color=["green", "red"])
    ax.set_ylabel("Probability")
    st.pyplot(fig)

    # Metrics
    st.markdown("### 🧠 Model Confidence")
    col1, col2 = st.columns(2)
    col1.metric("🟢 No Disease", f"{model.predict_proba(input_data)[0][0]:.2%}")
    col2.metric("🔴 Disease", f"{model.predict_proba(input_data)[0][1]:.2%}")
