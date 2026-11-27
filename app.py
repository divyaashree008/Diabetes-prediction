import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺")
st.title("🩺 Diabetes Prediction")
st.write("Enter the patient details to check diabetes risk.")

model = joblib.load("model.pkl")

col1, col2 = st.columns(2)
with col1:
    pregnancies = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose", 0, 300, 110)
    bp = st.number_input("Blood Pressure", 0, 200, 70)
    skin = st.number_input("Skin Thickness", 0, 100, 20)
with col2:
    insulin = st.number_input("Insulin", 0, 900, 80)
    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
    age = st.number_input("Age", 1, 120, 30)

if st.button("Predict"):
    data = pd.DataFrame(
        [[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]],
        columns=["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                 "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"],
    )
    result = model.predict(data)[0]
    if result == 1:
        st.error("⚠️ High risk of diabetes. Please consult a doctor.")
    else:
        st.success("✅ Low risk of diabetes.")
    st.caption("This is a student ML project, not medical advice.")
    