from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import  Pipeline
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, recall_score
from src.utils.logger import logger
from src.utils.helpers import save_object

def train(X_train, y_train, X_test, y_test, preprocessor,  params: dict = {}):
    logger.info("Training model...")
    pipelines = {
    "LGR": Pipeline([
        ("prep", preprocessor),
        ("model", LogisticRegression(random_state=42,
                                     class_weight="balanced"))
    ]),
    "KNC": Pipeline([
        ("prep", preprocessor),
        ("model", KNeighborsClassifier())
    ]),
    "RFC": Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(random_state=42,
                                         class_weight="balanced",))
    ]),
    "XGB": Pipeline([
        ("prep", preprocessor),
        ("model", XGBClassifier(random_state=42,
                                scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum(),
                                eval_metric="logloss",))
    ])
    }
    
    results = {}
    for name, pipeline in pipelines.items():
        logger.info(f"Training {name}...")
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)

        results[name] = recall

        logger.info(f"{name} Accuracy: {acc:.4f}")
        logger.info(f"{name} Recall Score: {recall:.4f}")

    best_model_name = max(results, key=results.get)
    best_model = pipelines[best_model_name]
    best_recall = results[best_model_name]

    logger.info(f"Best Model: {best_model_name} | Recall: {best_recall:.4f}")

    save_object("models/best_model.pkl", best_model)
    save_object("artifacts/preprocessor.pkl", best_model.named_steps["prep"])

    return best_model, best_recall
