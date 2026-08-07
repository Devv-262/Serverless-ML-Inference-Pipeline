# Serverless-ML-Inference-Pipeline

A production-ready, serverless machine learning inference API built with FastAPI and designed for deployment on cloud platforms (AWS Lambda / Vercel). 

This project demonstrates MLOps best practices by separating the heavy model training phase (via Google Colab) from the lightweight, scalable inference phase (deployed serverlessly).

## 💡 Potential Use Cases

You can train this pipeline for any tabular data classification/regression problem. Excellent use cases include:

1. **Credit Card Fraud Detection:** Predicts if a live transaction is fraudulent.
2. **Customer Churn Prediction:** Predicts if a user is likely to cancel their subscription.
3. **Medical Health Risk:** Evaluates patient vitals to determine the risk of a specific disease.
4. **House Price Estimation:** A regression model that predicts property value based on zip code, square footage, and bedrooms.

## 🏗️ Architecture

1. **Training Phase (Cloud GPU / Colab)**
   - Train a lightweight model (e.g., XGBoost, Random Forest).
   - Export the trained model as a `.pkl` or `.joblib` file.
2. **Inference Phase (FastAPI)**
   - Load the frozen model into memory.
   - Expose a `POST /predict` endpoint that validates JSON input using Pydantic.
3. **Deployment Phase (Serverless)**
   - Deploy to Vercel or AWS Lambda for zero-cost idle scaling.

## 📂 Project Structure

```text
Serverless-ML-Inference-Pipeline/
│
├── app/
│   ├── main.py            # FastAPI application and endpoint definitions
│   ├── schemas.py         # Pydantic models for strict validation
│   └── model_utils.py     # Helper functions to load model and run inference
│
├── model/
│   └── .gitkeep           # The frozen model (.pkl) goes here
│
├── notebooks/
│   └── train_model.ipynb  # Jupyter notebook containing the Colab training pipeline
│
└── requirements.txt       # Python dependencies
```
