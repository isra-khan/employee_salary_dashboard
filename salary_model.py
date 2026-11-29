"""Load saved estimators and apply the notebook-compatible prediction transform."""

import json
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parent
TRAINING_COLUMNS = [
    "Department", "Department_Name", "Division", "Gender", "Base_Salary",
    "Overtime_Pay", "Longevity_Pay", "Grade",
]
NOMINAL_COLUMNS = ["Gender", "Division", "Department_Name", "Department"]


def load_model_artifacts():
    models = {
        "Linear Regression": joblib.load(ROOT / "linear_regression_model.joblib"),
        "Random Forest": joblib.load(ROOT / "random_forest_model.joblib"),
    }
    scaler = joblib.load(ROOT / "scaler.joblib")
    metadata = json.loads((ROOT / "model_metadata.json").read_text())
    return models, scaler, metadata


def predict_base_salary(
    data: pd.DataFrame,
    model,
    scaler,
    metadata: dict,
    department_name: str,
    division: str,
    gender: str,
    grade: str,
    overtime: float,
    longevity: float,
) -> float:
    department_code = data.loc[data["Department_Name"] == department_name, "Department"].mode().iloc[0]
    prediction_row = pd.DataFrame([{
        "Department": department_code,
        "Department_Name": department_name,
        "Division": division,
        "Gender": gender,
        "Base_Salary": 0.0,
        "Overtime_Pay": overtime,
        "Longevity_Pay": longevity,
        "Grade": grade,
    }], columns=TRAINING_COLUMNS)
    grade_codes = {value: code for code, value in enumerate(metadata["grade_classes"])}
    if grade not in grade_codes:
        raise ValueError(f"Grade {grade} is not present in the model's training data.")
    prediction_row["Grade"] = prediction_row["Grade"].astype(str).map(grade_codes)
    encoded = pd.get_dummies(prediction_row, columns=NOMINAL_COLUMNS, drop_first=True)
    features = encoded.drop(columns="Base_Salary")
    features = features.reindex(columns=metadata["feature_columns"], fill_value=0)
    expected_features = getattr(model, "n_features_in_", features.shape[1])
    if features.shape[1] != expected_features:
        raise ValueError(
            f"Feature mismatch: the model expects {expected_features} inputs, "
            f"but the notebook preprocessing produced {features.shape[1]}."
        )
    return float(model.predict(scaler.transform(features))[0])
