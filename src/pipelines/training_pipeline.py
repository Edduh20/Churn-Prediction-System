from src.data_ingestion.collect_data import ingest_csv
from src.data_validation.validate_data import validate
from src.data_transformation.preprocess import transform
from src.model_training.train import train
from src.model_evaluation.evaluate import evaluate_classifier
from src.segmentation.segmentation import service_cols, segment
from src.clv.clv import calculate_clv
from src.utils.logger import logger

def run_ml_pipeline():
    logger.info("Starting training pipeline...")
    df = ingest_csv("data/Telco-Customer-Churn.csv")
    num_cols = ["tenure", "MonthlyCharges"]
    cat_cols = ["Contract", "PaymentMethod", "InternetService", *service_cols]
    required = ["customerID", "Churn", *num_cols, *cat_cols]
    if not validate(df, required):
        return
    
    X_train, X_test, y_train, y_test, preprocessor = transform(df, num_cols, cat_cols, "Churn")
    best_model, best_recall = train(X_train, y_train, X_test, y_test, preprocessor)
    preds = evaluate_classifier(best_model, X_test, y_test)

    segmented = segment(df)
    clv = calculate_clv(df)
    logger.info(f"Pipeline complete. Best recall: {best_recall:.4f}")

if __name__ == "__main__":
    run_ml_pipeline()