# Employee Salary Predictor

A Streamlit app that estimates annual base salary from department, division, gender, grade, overtime pay, and longevity pay.

## Run it

Install the dependencies and start the predictor:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The saved Linear Regression and Random Forest models, scaler, and metadata are included in this folder. The predictor uses those artifacts directly and does not need the source CSV at runtime.

To retrain the models, place `Employee_Salaries .csv` beside the scripts and run:

```bash
python train_models.py
```

The app shows the holdout performance for both models and lets you choose which one to use. Random Forest is selected by default because it had the lower mean absolute error in the saved evaluation. The result is a model estimate, not an official salary determination.
