"""Load saved estimators and apply the notebook-compatible prediction transform."""

import json
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parent
def load_model_artifacts():
    models = {
        "Linear Regression": joblib.load(ROOT / "linear_regression_model.joblib"),
        "Random Forest": joblib.load(ROOT / "random_forest_model.joblib"),
    }
    scaler = joblib.load(ROOT / "scaler.joblib")
    metadata = json.loads((ROOT / "model_metadata.json").read_text())
    return models, scaler, metadata


def predict_base_salary(
    model,
    scaler,
    metadata: dict,
    department_code: str,
    department_name: str,
    division: str,
    gender: str,
    grade: str,
    overtime: float,
    longevity: float,
) -> float:
    grade_codes = {value: code for code, value in enumerate(metadata["grade_classes"])}
    if grade not in grade_codes:
        raise ValueError(f"Grade {grade} is not present in the model's training data.")
    feature_columns = metadata["feature_columns"]
    features = pd.DataFrame(0.0, index=[0], columns=feature_columns)
    features.at[0, "Overtime_Pay"] = overtime
    features.at[0, "Longevity_Pay"] = longevity
    features.at[0, "Grade"] = grade_codes[grade]

    categories = {
        "Department": department_code,
        "Department_Name": department_name,
        "Division": division,
        "Gender": gender,
    }
    for column, value in categories.items():
        dummy_column = f"{column}_{value}"
        if dummy_column in features.columns:
            features.at[0, dummy_column] = 1.0

    expected_features = getattr(model, "n_features_in_", features.shape[1])
    if features.shape[1] != expected_features:
        raise ValueError(
            f"Feature mismatch: the model expects {expected_features} inputs, "
            f"but the notebook preprocessing produced {features.shape[1]}."
        )
    return float(model.predict(scaler.transform(features))[0])
