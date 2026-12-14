import pandas as pd
from fastapi import APIRouter, HTTPException
from api.schemas.prediction import PredictionSingleRequest, PredictionBatchRequest
from src.prediction.predict import predict, predict_batch
from src.utils.exception import CustomException


router = APIRouter(prefix="/predict", tags=["Predictions"])


@router.post("/")
def predict_single_endpoint(request: PredictionSingleRequest):
    try:
        return predict(request.input_data.model_dump())
    except CustomException as e: raise HTTPException(status_code=400,detail=str(e.__cause__ or e))


@router.post("/batch")
def predict_batch_endpoint(request: PredictionBatchRequest):
    try:
        rows = pd.DataFrame([row.model_dump() for row in request.rows])
        predictions = predict_batch(rows)
        return predictions.to_dict(orient="records")
    except CustomException as e: raise HTTPException(status_code=400,detail=str(e.__cause__ or e))
