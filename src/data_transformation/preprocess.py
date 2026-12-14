import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from src.utils.logger import logger

def transform(df: pd.DataFrame, num_cols: list, cat_cols: list, target_col: str, test_size: float = 0.2):
    logger.info("Starting transformation...")
    X = df[num_cols + cat_cols]  
    y = df[target_col]
    y = y.map({"Yes":1, "No":0})
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('one_hot', OneHotEncoder(handle_unknown = 'ignore'))
    ])
    preprocessor = ColumnTransformer(transformers=[
        ('num', numerical_transformer, num_cols),
        ('cat', categorical_transformer, cat_cols)
    ])
    return X_train, X_test, y_train, y_test, preprocessor
