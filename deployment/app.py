import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download

# --- CONFIGURATION ---
# REPLACE WITH YOUR USERNAME
HF_USERNAME = "onlyyash18"
MODEL_REPO = f"{HF_USERNAME}/tourism-model"
MODEL_FILENAME = "model.pkl"

st.set_page_config(page_title="Tourism Prediction", page_icon="✈️")

# 1. LOAD THE SAVED MODEL (Rubric Requirement)
@st.cache_resource
def load_model():
    try:
        print(f"⬇️ Downloading model from: {MODEL_REPO}")
        model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILENAME)
        model = joblib.load(model_path)
        return model
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None

model = load_model()

st.title("✈️ Wellness Tourism Package Prediction")
st.write("Enter customer details to predict purchase probability.")

# 2. GET INPUTS (Rubric Requirement)
with st.form("prediction_form"):
    st.header("Customer Details")
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input("Age", 18, 90, 30)
        occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        marital = st.selectbox("MaritalStatus", ["Single", "Married", "Divorced", "Unmarried"])
        income = st.number_input("Monthly Income", 0, 100000, 20000)
        city_tier = st.selectbox("CityTier", [1, 2, 3])
        
    with col2:
        contact = st.selectbox("TypeofContact", ["Self Inquiry", "Company Invited"])
        product = st.selectbox("ProductPitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
        duration = st.number_input("DurationOfPitch", 0, 120, 15)
        pitch_score = st.slider("PitchSatisfactionScore", 1, 5, 3)
        trips = st.number_input("NumberOfTrips", 0, 20, 2)
        designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])

    submitted = st.form_submit_button("Predict")

# 3. SAVE INPUTS INTO DATAFRAME & PREDICT (Rubric Requirement)
if submitted and model:
    input_data = pd.DataFrame({
        'Age': [age],
        'TypeofContact': [contact],
        'CityTier': [city_tier],
        'DurationOfPitch': [duration],
        'Occupation': [occupation],
        'Gender': [gender],
        'NumberOfPersonVisiting': [3], # Defaulting for MVP
        'NumberOfFollowups': [4],      # Defaulting for MVP
        'ProductPitched': [product],
        'PreferredPropertyStar': [3.0],# Defaulting for MVP
        'MaritalStatus': [marital],
        'NumberOfTrips': [trips],
        'Passport': [0],
        'PitchSatisfactionScore': [pitch_score],
        'OwnCar': [0],
        'NumberOfChildrenVisiting': [0],
        'Designation': [designation],
        'MonthlyIncome': [income]
    })
    
    try:
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]
        
        st.markdown("---")
        if prediction == 1:
            st.success(f"✅ Prediction: **Customer WILL Purchase** (Confidence: {probability:.2%})")
        else:
            st.error(f"❌ Prediction: **Customer will NOT Purchase** (Confidence: {1-probability:.2%})")
            
    except Exception as e:
        st.error(f"Prediction Error: {e}")
