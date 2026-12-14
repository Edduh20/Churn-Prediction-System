import json
import sys
from functools import lru_cache
import numpy as np
import pandas as pd

from src.segmentation.segmentation import cluster_cols, service_cols, add_service_count
from src.utils.exception import CustomException
from src.utils.helpers import load_object
from src.utils.logger import logger

tier_bands = (0.15, 0.30)
numeric_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
driver_labels = {
    "gender": "Gender", "SeniorCitizen": "Senior citizen", "Partner": "Partner", "Dependents": "Dependents",
    "tenure": "Tenure", "PhoneService": "Phone service", "MultipleLines": "Multiple lines",
    "InternetService": "Internet service", "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "TechSupport": "Tech support", "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies", "Contract": "Contract", "PaperlessBilling": "Paperless billing",
    "PaymentMethod": "Payment method", "MonthlyCharges": "Monthly charges", "TotalCharges": "Total charges",
}


@lru_cache(maxsize=1)
def _load_models() -> dict:
    with open("artifacts/cluster_names.json") as f:
        cluster_names = {int(k): v for k, v in json.load(f).items()}
    with open("artifacts/segment_actions.json") as f:
        segment_actions = json.load(f)
    with open("artifacts/clv_config.json") as f:
        max_months = json.load(f)["max_months"]
    return {
        "clv_model": load_object("models/clv_churn_model.joblib"),  
        "kmeans": load_object("models/kmeans_model.joblib"),
        "scaler": load_object("artifacts/cluster_scaler.joblib"),
        "cluster_names": cluster_names,
        "segment_actions": segment_actions,
        "max_months": max_months,
    }


def _risk_tier(prob: float) -> str:
    if prob >= tier_bands[1]:
        return "High"
    if prob >= tier_bands[0]:
        return "Medium"
    return "Low"


def _prepare(df: pd.DataFrame, clv_model) -> tuple:
    customer = df.copy()
    for col in numeric_cols:
        if col in customer.columns:
            customer[col] = pd.to_numeric(customer[col], errors="coerce")

    needed = list(clv_model.feature_names_in_)
    missing = [c for c in needed if c not in customer.columns and c != "TotalCharges"]
    if missing:
        raise ValueError(f"Missing input fields: {missing}")
    return customer, customer.reindex(columns=needed)  


def _score(customer: pd.DataFrame, features: pd.DataFrame, models: dict) -> pd.DataFrame:
    prob = models["clv_model"].predict_proba(features)[:, 1]

    months = 1 / np.maximum(prob, 1 / models["max_months"])

    segmented = add_service_count(customer, service_cols)
    cluster = models["kmeans"].predict(models["scaler"].transform(segmented[cluster_cols]))
    segment = pd.Series(cluster, index=customer.index).map(models["cluster_names"])

    return pd.DataFrame({
        "churn_prob": prob.round(3),
        "risk": [_risk_tier(p) for p in prob],
        "expected_months": months.round(1),
        "CLV": (customer["MonthlyCharges"].to_numpy() * months).round(2),
        "segment": segment,
        "recommended_action": segment.map(models["segment_actions"]),
    }, index=customer.index)


def _drivers(features: pd.DataFrame, models: dict, top_n: int = 3) -> list:
    if models.get("baseline") is None:
        return []
    prep = models["clv_model"].named_steps["prep"]
    coefs = models["clv_model"].named_steps["model"].coef_[0]
    encoded = prep.transform(features)
    encoded = encoded.toarray() if hasattr(encoded, "toarray") else np.asarray(encoded)

    effect = coefs * (encoded[0] - models["baseline"])
    names = [n.split("__", 1)[1].split("_", 1)[0] for n in prep.get_feature_names_out()]
    per_feature = pd.Series(effect, index=names).groupby(level=0).sum()
    top = per_feature.reindex(per_feature.abs().sort_values(ascending=False).index).head(top_n)
    return [{"feature": driver_labels.get(name, name), "effect": round(float(value), 3)} for name, value in top.items()]


def predict(input_data: dict) -> dict:
    try:
        models = _load_models()
        customer, features = _prepare(pd.DataFrame([input_data]), models["clv_model"])
        row = _score(customer, features, models).iloc[0]
        return {
            "churn_prob": float(row["churn_prob"]),
            "risk": row["risk"],
            "expected_months": float(row["expected_months"]),
            "CLV": float(row["CLV"]),
            "segment": row["segment"],
            "recommended_action": row["recommended_action"],
            "drivers": _drivers(features, models),
        }
    except Exception as e:
        logger.exception("Prediction failed")
        raise CustomException(e, sys) from e


def predict_batch(df: pd.DataFrame) -> pd.DataFrame:
    try:
        models = _load_models()
        customer, features = _prepare(df, models["clv_model"])
        output = _score(customer, features, models).drop(columns="expected_months")
        output.insert(0, "customerID", df["customerID"].to_numpy() if "customerID" in df.columns
                   else np.arange(1, len(df) + 1))
        output = output[["customerID", "churn_prob", "risk", "segment", "CLV", "recommended_action"]]
        return output.sort_values("churn_prob", ascending=False).reset_index(drop=True)
    except Exception as e:
        logger.exception("Batch prediction failed")
        raise CustomException(e, sys) from e