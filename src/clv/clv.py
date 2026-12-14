import json
import sys
import os
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from src.utils.exception import CustomException
from src.utils.logger import logger 
from src.utils.helpers import save_object, load_object
from src.segmentation.segmentation import add_service_count


segment_actions = {
    "At-risk high-spend newcomers": "Low-cost retention offer (e.g. move to a one-year contract)",
    "Premium loyalists": "Protect and reward (early access, loyalty perks)",
    "Loyal budget basics": "No action needed",
    "New low-engagement": "Low-cost onboarding nudges only",
}
service_cols = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
cluster_cols = ["tenure", "MonthlyCharges", "service_count"]


def unweighted_copy(churn_classifier):
    return clone(churn_classifier).set_params(model__class_weight=None, model__max_iter=1000)


def plot_shares(summary: pd.DataFrame, df: pd.DataFrame) -> None:
    shares = pd.DataFrame({
        "customers": summary["customers"] / summary["customers"].sum(),
        "churners": df.groupby("segment")["churn_flag"].sum() / df["churn_flag"].sum(),
        "CLV": summary["share_of_CLV"],
    }) * 100

    ax = shares.round(1).plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel("% of total")
    ax.set_title("Share of customers, churners and CLV by segment")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig("reports/figures/segment_share_customers_churners_clv.png", dpi=150, bbox_inches="tight")
    plt.close()


def calculate_clv(df: pd.DataFrame, max_months: int = 60, folds: int = 5, random_state: int = 42) -> pd.DataFrame:
    try:
        logger.info("Starting CLV calculation...")
        churn = df.copy()
        churn["TotalCharges"] = pd.to_numeric(churn["TotalCharges"], errors="coerce")

        churn_classifier = load_object("models/best_model.pkl")
        kmeans = load_object("models/kmeans_model.joblib")
        cluster_scaler = load_object("artifacts/cluster_scaler.joblib")
        with open("artifacts/cluster_names.json") as f:
            cluster_names = {int(k): v for k, v in json.load(f).items()}

        X = churn[list(churn_classifier.feature_names_in_)]
        y = churn["Churn"].map({"Yes": 1, "No": 0})

        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
        proba = cross_val_predict(unweighted_copy(churn_classifier), X, y, cv=cv, method="predict_proba")[:, 1]


        clv_df = churn[["customerID", "MonthlyCharges"]].copy()
        clv_df["churn_prob"] = proba
        clv_df["expected_months"] = 1 / clv_df["churn_prob"].clip(lower=1 / max_months)
        clv_df["CLV"] = clv_df["MonthlyCharges"] * clv_df["expected_months"]
        logger.info(f"Expected months:\n{clv_df['expected_months'].describe().round(1).to_string()}")
        logger.info(f"Share capped at {max_months} months: {(clv_df['expected_months'] >= max_months - 0.01).mean():.3f}")

    
        churn = add_service_count(churn, service_cols)
        churn["cluster"] = kmeans.predict(cluster_scaler.transform(churn[cluster_cols]))
        churn["segment"] = churn["cluster"].map(cluster_names)
        churn["churn_flag"] = y
        if set(segment_actions) != set(cluster_names.values()):
            raise ValueError("Segment names do not match the saved cluster names")


        segment_df = churn[["customerID", "segment", "churn_flag"]].merge(clv_df, on="customerID")
        summary = segment_df.groupby("segment").agg(
            customers=("customerID", "size"),
            avg_churn_prob=("churn_prob", "mean"),
            actual_churn_rate=("churn_flag", "mean"),
            avg_CLV=("CLV", "mean"),
            total_CLV=("CLV", "sum"),
        ).round(2)
        summary["share_of_CLV"] = (summary["total_CLV"] / summary["total_CLV"].sum()).round(3)
        logger.info(f"Segment summary:\n{summary.to_string()}")
        plot_shares(summary, segment_df)


        final = clv_df.merge(churn[["customerID", "cluster", "segment", "churn_flag"]], on="customerID")
        final["recommended_action"] = final["segment"].map(segment_actions)
        os.makedirs("data/processed", exist_ok=True)
        final.to_csv("data/processed/customer_segments_clv.csv", index=False)

        with open("artifacts/segment_actions.json", "w") as f:
            json.dump(segment_actions, f, indent=2)
        with open("artifacts/clv_config.json", "w") as f:
            json.dump({"max_months": max_months}, f)
        save_object("models/clv_churn_model.joblib", unweighted_copy(churn_classifier).fit(X, y))
        logger.info("Saved customer table, CLV model and app config files")
        return final
    except Exception as e:
        logger.exception("CLV calculation failed")
        raise CustomException(e, sys) from e