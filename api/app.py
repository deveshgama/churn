from fastapi import FastAPI
import joblib
import numpy as np

app = FastAPI(title="Churn Prediction API")

model = joblib.load("models/churn_model.pkl")
scaler = joblib.load("models/scaler.pkl")

@app.get("/")
def root():
    return {"message": "ML Pipeline API Running"}

@app.post("/predict")
def predict(features: list):
    data = scaler.transform([features])
    prediction = model.predict(data)
    return {"churn": int(prediction[0])}
