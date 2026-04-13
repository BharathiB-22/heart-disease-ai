import matplotlib.pyplot as plt
import streamlit as st
import joblib
import numpy as np

# ======================
# Load model and scaler
# ======================
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

# Feature names (same order as training)
feature_names = [
    "Age",
    "Sex",
    "Chest Pain Type",
    "Resting Blood Pressure",
    "Cholesterol",
    "Fasting Blood Sugar",
    "Resting ECG",
    "Maximum Heart Rate",
    "Exercise Induced Angina",
    "ST Depression (Oldpeak)",
    "ST Segment Slope",
    "Number of Major Vessels",
    "Thalassemia"
]

# ======================
# UI Title
# ======================
st.title("❤️ Heart Disease Prediction (Explainable AI)")
st.write("Enter patient details to predict heart disease risk")

st.markdown("---")

# ======================
# USER INPUTS
# ======================
age = st.number_input("Age", min_value=1, max_value=120, value=50)
sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
cp = st.selectbox("Chest Pain Type (cp)", [0, 1, 2, 3])
trestbps = st.number_input("Resting Blood Pressure (trestbps)", 80, 200, 120)
chol = st.number_input("Cholesterol (chol)", 100, 600, 200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
restecg = st.selectbox("Resting ECG (restecg)", [0, 1, 2])
thalach = st.number_input("Max Heart Rate (thalach)", 60, 220, 150)
exang = st.selectbox("Exercise Induced Angina (exang)", [0, 1])
oldpeak = st.number_input("Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
slope = st.selectbox("Slope of ST Segment (slope)", [0, 1, 2])
ca = st.selectbox("Number of Major Vessels (ca)", [0, 1, 2, 3])
thal = st.selectbox("Thalassemia (thal)", [1, 2, 3])

# ======================
# PREDICTION + EXPLANATION + DASHBOARD
# ======================
if st.button("🔍 Predict Heart Disease"):
    
    input_data = np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                             thalach, exang, oldpeak, slope, ca, thal]])
    
    input_scaled = scaler.transform(input_data)
    
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.markdown("---")
    
    if prediction == 1:
        st.error(f"⚠️ High Risk of Heart Disease\n\nProbability: {probability:.2%}")
    else:
        st.success(f"✅ Low Risk of Heart Disease\n\nProbability: {probability:.2%}")

    # ======================
    # FEATURE CONTRIBUTIONS
    # ======================
    coefficients = model.coef_[0]
    contributions = coefficients * input_scaled[0]

    # ---------- Top 3 (Text Explanation)
    top_text_idx = np.argsort(np.abs(contributions))[-3:][::-1]

    st.markdown("### 🧠 Top Factors Influencing This Prediction")

    for idx in top_text_idx:
        if contributions[idx] > 0:
            st.write(f"🔴 **{feature_names[idx]}** increased the risk")
        else:
            st.write(f"🟢 **{feature_names[idx]}** reduced the risk")

    # ---------- Dashboard Graph
    top_n = 5
    top_graph_idx = np.argsort(np.abs(contributions))[-top_n:]

    top_features = [feature_names[i] for i in top_graph_idx]
    top_values = contributions[top_graph_idx]

    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["red" if v > 0 else "green" for v in top_values]

    ax.barh(top_features, top_values, color=colors)
    ax.axvline(0, color="black")
    ax.set_title("Feature Contribution to Prediction")

    st.pyplot(fig)
