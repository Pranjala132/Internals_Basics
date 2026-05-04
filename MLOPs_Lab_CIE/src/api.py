"""
FastAPI endpoint for model serving
"""
from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI()

# Load model on startup
model = None

@app.on_event("startup")
async def load_model():
    global model
    with open("models/best_model.pkl", "rb") as f:
        model = pickle.load(f)

class PredictionRequest(BaseModel):
    feature1: float
    feature2: float

class PredictionResponse(BaseModel):
    prediction: int
    confidence: float

@app.post("/predict")
async def predict(request: PredictionRequest):
    """Make a prediction"""
    features = np.array([[request.feature1, request.feature2]])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    confidence = max(probabilities)
    
    return PredictionResponse(prediction=int(prediction), confidence=float(confidence))

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "healthy"}
