# Employee Pay Dashboard

An interactive Streamlit dashboard for exploring the employee salary dataset and the findings in `employeesalaryanalysis.ipynb`.

## Run it

From this folder, install the app dependencies and start Streamlit:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The dashboard reads `Employee_Salaries .csv` from the same folder as `app.py`.

## What's included

- Shared filters for department, division, gender, grade and base salary
- Overview of salary distribution, department averages, pay components and gender salary distributions
- Department rankings and salary spread comparisons
- Pay by grade, supplemental pay, salary/overtime relationships and compensation composition
- Searchable employee-level records with CSV download
- The notebook's linear, ridge and random forest test metrics

The app drops exact duplicate rows and fills missing grades with the most common grade, following the notebook's preparation steps. Total compensation is calculated as base salary plus overtime and longevity pay. All comparisons are descriptive; the dataset has no time field or person-level identifiers.
