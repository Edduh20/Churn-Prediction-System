"""FastAPI app — serves model predictions."""
from fastapi import FastAPI
from pydantic import BaseModel
from src import predict

app = FastAPI(title="ML Model API", version="0.1.0")

class PredictionRequest(BaseModel):
    # Replace with your actual feature fields
    feature1: float
    feature2: float

@app.get("/")
def root():
    return {"status": "ok", "message": "ML Model API is running"}

@app.post("/predict")
def predict_endpoint(request: PredictionRequest):
    result = predict(request.dict())
    return {"prediction": result}
