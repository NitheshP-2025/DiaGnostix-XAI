import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the pre-trained model and scaler
model = joblib.load('diabetes_model.pkl')
scaler = joblib.load('scaler.pkl')

# 2. Page Configuration
st.set_page_config(page_title="XAI Diabetes Analytics", layout="wide", page_icon="🏥")
st.title("🏥 Intelligent Diabetes Diagnostic Dashboard (With Explainable AI)")
st.write("A real-time, transparent clinical tool powered by a robust Random Forest Ensemble.")

st.markdown("---")

# 3. Create a clean two-column layout for inputs and analytics
input_col, visual_col = st.columns([1, 1.2])

with input_col:
    st.subheader("📋 Patient Clinical Metrics")
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0, step=1)
    glucose = st.slider("Plasma Glucose Concentration (mg/dL)", min_value=0, max_value=200, value=100)
    blood_pressure = st.slider("Diastolic Blood Pressure (mm Hg)", min_value=0, max_value=150, value=70)
    skin_thickness = st.slider("Triceps Skin Fold Thickness (mm)", min_value=0, max_value=100, value=20)
    insulin = st.slider("2-Hour Serum Insulin (mu U/ml)", min_value=0, max_value=900, value=80)
    bmi = st.number_input("Body Mass Index (BMI)", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
    pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
    age = st.slider("Patient Age (Years)", min_value=0, max_value=120, value=30)

with visual_col:
    st.subheader("🔍 Explainable AI (XAI) Diagnostic Window")
    st.write("Adjust features on the left and click 'Analyze' to map out the model's logic instantly.")
    
    # Setup trigger button
    if st.button("Run Diagnostic Evaluation", type="primary"):
        # Format and scale inputs
        feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
        raw_features = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, pedigree, age]])
        scaled_features = scaler.transform(raw_features)
        
        # Get predictions and exact probability strings
        prediction = model.predict(scaled_features)[0]
        probability = model.predict_proba(scaled_features)[0][1] * 100
        
        # Display Outcome
        st.markdown("### **Diagnostic Prediction**")
        if prediction == 1:
            st.error(f"⚠️ **High Risk Profile:** The model calculates a **{probability:.1f}%** probability of diabetes. Fasting panels recommended.")
        else:
            st.success(f"✅ **Low Risk Profile:** The model calculates a **{probability:.1f}%** probability of diabetes. Patient scales within standard margins.")
            
        st.markdown("---")
        st.markdown("### **Why did the model make this decision?**")
        st.write("This local XAI chart breaks down how much weight the algorithm assigned to each of the patient's metrics:")

        # Calculate localized importance (Feature value multiplied by global feature weight)
        global_importances = model.feature_importances_
        # Use absolute scaled values to show magnitude of impact
        local_impact = np.abs(scaled_features[0]) * global_importances
        local_impact = (local_impact / local_impact.sum()) * 100 # Normalize to percentage
        
        # Create Dataframe for chart
        xai_df = pd.DataFrame({'Clinical Metric': feature_names, 'Impact on Decision (%)': local_impact})
        xai_df = xai_df.sort_values(by='Impact on Decision (%)', ascending=True)
        
        # Plotting the localized explanation chart
        fig, ax = plt.subplots(figsize=(6, 3.5))
        colors = ['#ff4b4b' if prediction == 1 else '#00cc96' for _ in range(len(xai_df))]
        sns.barplot(x='Impact on Decision (%)', y='Clinical Metric', data=xai_df, palette=colors, ax=ax)
        ax.set_xlabel("Contribution Weight (%)")
        ax.set_ylabel("")
        sns.despine()
        
        st.pyplot(fig)
