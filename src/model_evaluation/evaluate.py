"""Compute metrics and generate reports."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, PrecisionRecallDisplay, RocCurveDisplay)
from src.utils.logger import logger

def plot_confusion_matrix(y_test, preds) -> None:
    with sns.plotting_context("notebook", font_scale=1.5):
        plt.subplots(figsize=(4, 3))
        sns.heatmap(confusion_matrix(y_test, preds), annot=True, fmt="d", cbar=True, cmap="Blues")
        plt.xlabel("Predicted label")
        plt.ylabel("True label")
        plt.title("Confusion Matrix")
        plt.savefig("reports/figures/confusion_matrix.png", dpi=150, bbox_inches="tight")
        plt.close()

def evaluate_classifier(model, X_test, y_test):
    preds = model.predict(X_test)

    logger.info(
        f"Accuracy: {accuracy_score(y_test, preds) * 100:.2f}% | "
        f"Precision: {precision_score(y_test, preds):.2f} | "
        f"Recall: {recall_score(y_test, preds):.2f} | "
        f"F1: {f1_score(y_test, preds):.2f}"
    )
    logger.info("Report:\n" + classification_report(y_test, preds))

    plot_confusion_matrix(y_test, preds)

    RocCurveDisplay.from_estimator(model, X_test, y_test)
    plt.savefig("reports/figures/roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    PrecisionRecallDisplay.from_estimator(model, X_test, y_test)
    plt.savefig("reports/figures/precision_recall_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    logger.info("Saved confusion matrix, ROC curve and precision-recall curve to reports/figures")
    return preds