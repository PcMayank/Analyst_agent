import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, f1_score
from utils.llm_client import ask_llm
import json


def drop_id_like_columns(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """
    Drops columns that look like unique identifiers (e.g., customerID) —
    these have near-100% unique values and carry no predictive signal.
    """
    df = df.copy()
    cols_to_drop = []
    for col in df.columns:
        if col == target_col:
            continue
        uniqueness_ratio = df[col].nunique() / len(df)
        if uniqueness_ratio > 0.9:
            cols_to_drop.append(col)
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)
    return df


def coerce_numeric_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Some columns look numeric but are stored as text with blank strings
    (e.g., TotalCharges in Telco dataset). Detect and convert these safely.
    """
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        non_null_ratio = converted.notna().sum() / len(df)
        if non_null_ratio > 0.9:
            df[col] = converted
            df[col] = df[col].fillna(df[col].median())
    return df


def detect_task_type(df: pd.DataFrame, target_col: str) -> str:
    """
    Decides regression vs classification based on target column properties.
    """
    unique_vals = df[target_col].nunique()
    if pd.api.types.is_numeric_dtype(df[target_col]) and unique_vals > 15:
        return "regression"
    return "classification"


def train_and_compare_models(df: pd.DataFrame, target_col: str) -> dict:
    """
    Trains multiple candidate models, compares them, returns results + best model info.
    """
    df = df.copy()

    # Clean up ID columns and mis-typed numeric columns before anything else
    df = drop_id_like_columns(df, target_col)
    df = coerce_numeric_text_columns(df)

    # Basic preprocessing: encode categoricals
    df = pd.get_dummies(df, drop_first=True)

    if target_col not in df.columns:
        matches = [c for c in df.columns if c.startswith(target_col)]
        if matches:
            target_col = matches[0]
        else:
            raise ValueError(f"Target column '{target_col}' not found after preprocessing.")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    task_type = detect_task_type(df, target_col)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    results = {}

    if task_type == "regression":
        models = {
            "LinearRegression": LinearRegression(),
            "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
            "GradientBoosting": GradientBoostingRegressor(random_state=42),
        }
        for name, model in models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            results[name] = {
                "rmse": float(mean_squared_error(y_test, preds) ** 0.5),
                "r2_score": float(r2_score(y_test, preds)),
            }
        best_model_name = min(results, key=lambda k: results[k]["rmse"])

    else:
        models = {
            "LogisticRegression": LogisticRegression(max_iter=1000),
            "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
            "GradientBoosting": GradientBoostingClassifier(random_state=42),
        }
        for name, model in models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            results[name] = {
                "accuracy": float(accuracy_score(y_test, preds)),
                "f1_score": float(f1_score(y_test, preds, average="weighted")),
            }
        best_model_name = max(results, key=lambda k: results[k]["accuracy"])

    best_model = models[best_model_name]

    # Feature importance — handles both tree models and linear models
    feature_importance = {}
    if hasattr(best_model, "feature_importances_"):
        feature_importance = dict(zip(X.columns, best_model.feature_importances_.tolist()))
        feature_importance = dict(sorted(feature_importance.items(), key=lambda x: -x[1])[:10])
    elif hasattr(best_model, "coef_"):
        coefs = best_model.coef_[0] if best_model.coef_.ndim > 1 else best_model.coef_
        feature_importance = dict(zip(X.columns, [abs(c) for c in coefs.tolist()]))
        feature_importance = dict(sorted(feature_importance.items(), key=lambda x: -x[1])[:10])

    return {
        "task_type": task_type,
        "results": results,
        "best_model_name": best_model_name,
        "feature_importance": feature_importance,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }