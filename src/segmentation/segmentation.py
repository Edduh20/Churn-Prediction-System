import json
import sys
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from src.utils.exception import CustomException
from src.utils.logger import logger 
from src.utils.helpers import save_object


service_cols = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
cluster_cols = ["tenure", "MonthlyCharges", "service_count"]


cluster_names = {
    0: "Loyal budget basics",
    1: "At-risk high-spend newcomers",
    2: "Premium loyalists",
    3: "New low-engagement",
}


def add_service_count(df: pd.DataFrame, service_cols: list) -> pd.DataFrame:
    df = df.copy()
    df["service_count"] = (df[service_cols] == "Yes").sum(axis=1) + (df["InternetService"] != "No")
    return df


def plot_elbow_silhouette(scaled_values: np.ndarray, random_state: int = 42) -> None:
    k_values = range(2, 9)
    inertias, silhouettes = [], []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        model.fit(scaled_values)
        inertias.append(model.inertia_)
        silhouettes.append(silhouette_score(scaled_values, model.labels_))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(k_values, inertias, marker="o")
    axes[0].set_title("Elbow (Inertia)")
    axes[0].set_xlabel("k")
    axes[1].plot(k_values, silhouettes, marker="o")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("k")
    fig.savefig("reports/figures/kmeans_elbow_silhouette.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def profile_clusters(df: pd.DataFrame) -> pd.DataFrame:
    df = df.assign(churn_flag=df["Churn"].map({"Yes": 1, "No": 0}))
    return df.groupby("cluster").agg(
        size=("cluster", "size"),
        avg_tenure=("tenure", "mean"),
        avg_monthly=("MonthlyCharges", "mean"),
        avg_services=("service_count", "mean"),
        churn_rate=("churn_flag", "mean"),
    ).round(2)


def segment(df: pd.DataFrame, service_cols: list = service_cols, cluster_cols: list = cluster_cols,
            cluster_names: dict = cluster_names, n_clusters: int = 4, random_state: int = 42) -> pd.DataFrame:
    try:
        logger.info(f"Starting segmentation (n={len(df)})...")
        churn_copy = add_service_count(df, service_cols)

        scaler = StandardScaler()
        scaled_values = scaler.fit_transform(churn_copy[cluster_cols])

        plot_elbow_silhouette(scaled_values, random_state)
        kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        kmeans.fit(scaled_values)
        churn_copy["cluster"] = kmeans.labels_

        logger.info(f"Silhouette: {silhouette_score(scaled_values, kmeans.labels_):.3f}")
        logger.info(f"Cluster profile:\n{profile_clusters(churn_copy).to_string()}")
        churn_copy["segment"] = churn_copy["cluster"].map(cluster_names)

        save_object("models/kmeans_model.joblib", kmeans)
        save_object("artifacts/cluster_scaler.joblib", scaler)
        with open("artifacts/cluster_names.json", "w") as f:
            json.dump(cluster_names, f)
        logger.info("Saved model, scaler and cluster names")
        return churn_copy
    except Exception as e:
        logger.exception("Segmentation failed")
        raise CustomException(e, sys) from e