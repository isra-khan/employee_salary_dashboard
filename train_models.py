"""Train salary models using the preprocessing sequence in the analysis notebook."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Employee_Salaries .csv"
TARGET = "Base_Salary"
NOMINAL_COLUMNS = ["Gender", "Division", "Department_Name", "Department"]


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    source_rows = len(data)
    grade_missing = int(data["Grade"].isna().sum())
    data["Grade"] = data["Grade"].fillna(data["Grade"].mode().iloc[0])
    duplicate_count = int(data.duplicated().sum())
    data = data.drop_duplicates().copy()

    grade_encoder = LabelEncoder()
    data["Grade"] = grade_encoder.fit_transform(data["Grade"].astype(str))
    encoded = pd.get_dummies(data, columns=NOMINAL_COLUMNS, drop_first=True)

    features = encoded.drop(columns=TARGET)
    target = encoded[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
    }
    metrics = {}
    for name, model in models.items():
        model.fit(x_train_scaled, y_train)
        predictions = model.predict(x_test_scaled)
        metrics[name] = {
            "r2": float(r2_score(y_test, predictions)),
            "mae": float(mean_absolute_error(y_test, predictions)),
        }
        output_name = (
            "linear_regression_model.joblib"
            if name == "Linear Regression"
            else "random_forest_model.joblib"
        )
        joblib.dump(model, ROOT / output_name)
        print(f"{name}: R²={metrics[name]['r2']:.4f}, MAE=${metrics[name]['mae']:,.2f}")

    joblib.dump(scaler, ROOT / "scaler.joblib")
    metadata = {
        "feature_columns": features.columns.tolist(),
        "grade_classes": grade_encoder.classes_.tolist(),
        "metrics": metrics,
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "source_rows": int(source_rows),
        "clean_rows": int(len(data)),
        "missing_grades_filled": grade_missing,
        "duplicate_rows_removed": duplicate_count,
        "preprocessing": "Grade LabelEncoder; nominal fields get_dummies(drop_first=True); StandardScaler fitted on train split",
        "target": TARGET,
    }
    (ROOT / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved models and metadata in {ROOT}")


if __name__ == "__main__":
    main()
