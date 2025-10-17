# DeepCSAT — E-commerce Customer Satisfaction Prediction

## Overview
DeepCSAT is a deep learning-based project that predicts **Customer Satisfaction Score (CSAT)** for e-commerce interactions.  
It leverages an Artificial Neural Network (ANN) trained on customer interaction data and feedback to forecast CSAT, helping businesses monitor service quality and improve customer retention.

---

## Features
- Predict CSAT Score in real-time using a trained ANN model
- Streamlit dashboard for interactive predictions
- Upload CSV datasets via drag & drop
- Display CSAT distribution with histogram
- Optional: Filter by agent, category, or customer city (enhancements possible)

---

## Folder Structure
Csat Project/
├── app.py # Streamlit dashboard
├── models/
│ ├── deepcsat_model.keras # Trained ANN model
│ └── scaler.pkl # Scaler for preprocessing
├── data/
│ └── sample_input.csv # Sample dataset for demo
├── requirements.txt # Python dependencies
├── README.md
└── .gitignore