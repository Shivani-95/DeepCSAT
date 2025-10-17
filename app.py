import streamlit as st
import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import joblib
import matplotlib.pyplot as plt

st.title("🧠 DeepCSAT – E-commerce Customer Satisfaction Predictor")

# Upload CSV
uploaded_file = st.file_uploader("Upload Customer Data CSV", type="csv")

if uploaded_file:
    data = pd.read_csv(uploaded_file)
    st.subheader("Preview of Uploaded Data")
    st.dataframe(data.head())

    # Load saved model & scaler
    model = load_model("deepcsat_model.keras")
    scaler = joblib.load("scaler.pkl")

    # Preprocessing: encode categorical columns if needed
    categorical_cols = ['channel_name', 'category', 'Sub-category', 'Customer_City', 
                        'Product_category', 'Agent_name', 'Supervisor', 'Manager', 
                        'Tenure Bucket', 'Agent Shift']

    data_encoded = pd.get_dummies(data, columns=categorical_cols, drop_first=True)

    # Align columns with training data
    # (Important if CSV has missing or extra columns)
    model_input_cols = scaler.feature_names_in_
    for col in model_input_cols:
        if col not in data_encoded.columns:
            data_encoded[col] = 0
    data_encoded = data_encoded[model_input_cols]

    # Normalize features
    X_new = scaler.transform(data_encoded)

    # Predict CSAT Score
    predictions = model.predict(X_new)
    data['Predicted_CSAT'] = predictions.round(2)

    st.subheader("Predicted CSAT Scores")
    st.dataframe(data[['Predicted_CSAT']])

    # Plot histogram
    st.subheader("CSAT Score Distribution")
    fig, ax = plt.subplots()
    ax.hist(predictions, bins=5, color='skyblue', edgecolor='black')
    ax.set_xlabel("CSAT Score")
    ax.set_ylabel("Frequency")
    st.pyplot(fig)
