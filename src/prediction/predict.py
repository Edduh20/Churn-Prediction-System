"""Load saved model and run inference."""
import pandas as pd
from src import load_object
from src import logger

def predict(input_data: dict) -> list:
    model = load_object("models/best_model.pkl")
    scaler = load_object("artifacts/scaler.pkl")
    df = pd.DataFrame([input_data])
    scaled = scaler.transform(df)
    return model.predict(scaled).tolist()
