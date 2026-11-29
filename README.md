# Employee Pay Dashboard

An interactive Streamlit dashboard for exploring the employee salary dataset and the findings in `employeesalaryanalysis.ipynb`.

## Run it

Use Python 3.12 or 3.13. From this folder, install the app dependencies and start Streamlit:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The committed Linear Regression and Random Forest models can be retrained from the source CSV with:

```bash
python train_models.py
```

The dashboard reads `Employee_Salaries .csv` from the same folder as `app.py`.

## What's included

- Shared filters for department, division, gender, grade and base salary
- Overview of salary distribution, department averages, pay components and gender salary distributions
- Department rankings and salary spread comparisons
- Pay by grade, supplemental pay, salary/overtime relationships and compensation composition
- Searchable employee-level records with CSV download
- Holdout metrics for Linear Regression and Random Forest
- A base-salary prediction panel powered by the better-performing Random Forest model

The app drops exact duplicate rows and fills missing grades with the most common grade, following the notebook's preparation steps. Total compensation is calculated as base salary plus overtime and longevity pay. All comparisons are descriptive; the dataset has no time field or person-level identifiers.

The prediction panel uses the committed `linear_regression_model.joblib`, `random_forest_model.joblib`, and `scaler.joblib` artifacts. It recreates the notebook's label encoding, one-hot encoding and feature scaling before predicting base salary. Scikit-learn is pinned to the model artifact's training version.
