"""Streamlit interface for the saved employee salary predictor."""

import pandas as pd
import streamlit as st

from salary_model import load_model_artifacts, predict_base_salary


st.set_page_config(page_title="Salary Predictor", page_icon="💼", layout="wide")
st.markdown(
    """
    <style>
      :root {
        --navy: #243b64;
        --navy-deep: #172a4a;
        --mist: #e9eff8;
        --paper: #f5f7fb;
        --teal: #168c8c;
        --ink: #243247;
        --muted: #6c7889;
      }
      .stApp { background: var(--paper); color: var(--ink); }
      [data-testid="stAppViewContainer"] > .main { background: var(--paper); }
      .block-container { max-width: 1160px; padding-top: 2.5rem; padding-bottom: 4rem; }
      h1, h2, h3 { color: var(--navy-deep); letter-spacing: -0.035em; }
      h1 { font-size: 2.65rem !important; font-weight: 760 !important; margin-bottom: .35rem !important; }
      h2 { font-size: 1.25rem !important; font-weight: 700 !important; }
      p, label, [data-testid="stCaptionContainer"] { color: var(--muted); }
      .hero { padding: 1.6rem 1.8rem; margin-bottom: 1.25rem; border-radius: 22px;
              background: linear-gradient(118deg, #172a4a 0%, #243b64 64%, #176b75 100%);
              border: 1px solid #253d64; position: relative; overflow: hidden; }
      .hero:after { content: ""; position: absolute; width: 230px; height: 230px; right: 6%; top: -120px;
                    border-radius: 50%; border: 34px solid rgba(145,222,216,.15); }
      .eyebrow { color: #82d5cf; font-size: .72rem; font-weight: 800; letter-spacing: .16em;
                 text-transform: uppercase; margin-bottom: .55rem; }
      .hero h1 { color: #fff; position: relative; z-index: 1; }
      .hero p { margin: 0; font-size: 1rem; color: #d9e4f1; position: relative; z-index: 1; }
      .section-kicker { color: #168c8c; font-size: .7rem; font-weight: 800; letter-spacing: .13em;
                        text-transform: uppercase; margin-bottom: .25rem; }
      div[data-testid="stForm"] { padding: 1.35rem 1.5rem 1.1rem; border-radius: 20px;
                                    border: 1px solid #dce5f0; background: #fff;
                                    box-shadow: 0 12px 32px rgba(36,59,100,.07); }
      div[data-testid="stSelectbox"] > div > div,
      div[data-testid="stNumberInput"] > div > div { border-radius: 10px; }
      div[data-testid="stSelectbox"] label, div[data-testid="stNumberInput"] label { color: #435675; font-weight: 600; }
      div[data-testid="stFormSubmitButton"] button { min-height: 3rem; border-radius: 11px;
          background: var(--navy); border: 1px solid var(--navy); color: white; font-weight: 700;
          transition: background .15s ease, transform .15s ease; }
      div[data-testid="stFormSubmitButton"] button:hover { background: var(--navy-deep); border-color: var(--navy-deep); transform: translateY(-1px); }
      div[data-testid="stMetric"] { margin-top: .25rem; padding: 1rem 1.1rem; border-radius: 16px;
          border: 1px solid #d9e4f0; background: linear-gradient(120deg, #fff, #eef5fb); }
      div[data-testid="stMetricLabel"] { color: #526b8f; font-weight: 650; }
      div[data-testid="stMetricValue"] { color: var(--navy-deep); font-size: 1.8rem; font-weight: 800; }
      div[data-testid="stExpander"] { border: 1px solid #dce5f0; border-radius: 14px; background: rgba(255,255,255,.72); }
      [data-testid="stDataFrame"] { border: 1px solid #dce5f0; border-radius: 12px; overflow: hidden; }
      .result-total { padding: .85rem 1rem; margin-top: .7rem; border-radius: 12px;
          border: 1px solid #d9ebe9; background: #edf7f5; color: #315d62; }
      .result-total strong { color: #176b75; font-size: 1.1rem; }
      .helper-card { padding: 1rem 1.1rem; border-radius: 14px; background: #edf2f9;
          border: 1px solid #dce5f0; color: #52647d; font-size: .9rem; line-height: 1.55; }
      hr { border-color: #dce5f0; }
      @media (max-width: 640px) {
        .block-container { padding: 1.2rem 1rem 2.5rem; }
        h1 { font-size: 2.1rem !important; }
        .hero { padding: 1.25rem; }
        div[data-testid="stForm"] { padding: 1rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def encoded_options(metadata: dict, column: str) -> list[str]:
    """Recover categories represented by one-hot columns in the model metadata."""
    prefix = f"{column}_"
    return sorted(
        feature[len(prefix):]
        for feature in metadata["feature_columns"]
        if feature.startswith(prefix)
        and not (column == "Department" and feature.startswith("Department_Name_"))
    )


def money(value: float) -> str:
    return f"${value:,.0f}"


st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Workforce intelligence&nbsp;&nbsp; / &nbsp;&nbsp;Salary tools</div>
      <h1>Employee Salary Predictor</h1>
      <p>Build a clear salary estimate from role, grade, and annual supplemental pay.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    models, scaler, metadata = load_model_artifacts()
except Exception as exc:
    st.error(f"Could not load the saved model files: {exc}")
    st.stop()

departments = encoded_options(metadata, "Department")
department_names = encoded_options(metadata, "Department_Name")
divisions = encoded_options(metadata, "Division")
genders = encoded_options(metadata, "Gender")
# Gender_F is the dropped first category when training retained only Gender_M.
if "M" in genders and "F" not in genders:
    genders.append("F")
reference = ""

def options_or_reference(values: list[str]) -> list[str]:
    return [reference, *values]


def category_value(selection: str) -> str:
    # A blank selection creates no known one-hot columns, matching the omitted baseline.
    return "__reference_category__" if selection == reference else selection


rf_scores = metadata["metrics"].get("Random Forest", {})
summary = st.columns(3)
summary[0].metric("Random Forest R²", f"{rf_scores.get('r2', 0):.3f}")
summary[1].metric("Typical error (MAE)", money(rf_scores.get("mae", 0)))
summary[2].metric("Evaluation records", f"{metadata['test_rows']:,}")

st.markdown('<div class="section-kicker">Create an estimate</div>', unsafe_allow_html=True)
form_col, result_col = st.columns([1.35, .85], gap="large")

with form_col:
    with st.form("salary_prediction"):
        st.subheader("Role profile")
        first_row = st.columns(2)
        department_name = first_row[0].selectbox(
            "Department", options_or_reference(department_names),
            help="Leave blank to use the model’s reference category.",
        )
        department_code = first_row[1].selectbox(
            "Department code", options_or_reference(departments),
            help="Leave blank to use the model’s reference category.",
        )
        second_row = st.columns(2)
        division = second_row[0].selectbox("Division", options_or_reference(divisions))
        gender = second_row[1].selectbox("Gender", options_or_reference(genders))
        third_row = st.columns(2)
        grade = third_row[0].selectbox("Grade", sorted(metadata["grade_classes"]))
        model_names = list(models)
        model_name = third_row[1].selectbox(
            "Prediction model", model_names,
            index=model_names.index("Random Forest") if "Random Forest" in model_names else 0,
        )

        st.markdown("#### Annual supplemental pay")
        pay_row = st.columns(2)
        overtime = pay_row[0].number_input(
            "Overtime pay ($)", min_value=0.0, step=500.0, format="%.0f",
        )
        longevity = pay_row[1].number_input(
            "Longevity pay ($)", min_value=0.0, step=100.0, format="%.0f",
        )
        submitted = st.form_submit_button("Calculate salary estimate", type="primary", use_container_width=True)

with result_col:
    st.markdown("<div class='section-kicker'>Your result</div>", unsafe_allow_html=True)
    if submitted:
        try:
            prediction = predict_base_salary(
                models[model_name],
                scaler,
                metadata,
                category_value(department_code),
                category_value(department_name),
                category_value(division),
                category_value(gender),
                grade,
                overtime,
                longevity,
            )
            st.metric("Estimated annual base salary", money(prediction))
            st.markdown(
                f"<div class='result-total'>Estimated total compensation<br><strong>{money(prediction + overtime + longevity)}</strong></div>",
                unsafe_allow_html=True,
            )
            st.caption(f"Estimate from {model_name}. This is not an official salary determination.")
        except Exception as exc:
            st.error(f"Could not run the prediction: {exc}")
    else:
        st.info("Complete the role and pay details, then calculate to see the estimate here.")

    st.markdown("#### How it works")
    st.markdown(
        "<div class='helper-card'><b>1.</b> Choose role and grade details.<br>"
        "<b>2.</b> Enter annual overtime and longevity pay.<br>"
        "<b>3.</b> Compare the estimate with the model’s test performance below.</div>",
        unsafe_allow_html=True,
    )

st.markdown("### Model performance")
st.caption("Holdout results from the saved training run. Random Forest is selected by default because it had the lower average error.")
with st.expander("Compare models", expanded=False):
    score_rows = [
        {
            "Model": name,
            "R²": scores["r2"],
            "Mean absolute error": scores["mae"],
        }
        for name, scores in metadata["metrics"].items()
    ]
    st.dataframe(
        pd.DataFrame(score_rows),
        hide_index=True,
        use_container_width=True,
        column_config={
            "R²": st.column_config.NumberColumn(format="%.3f"),
            "Mean absolute error": st.column_config.NumberColumn(format="$%.0f"),
        },
    )
    st.caption(
        f"Evaluation used {metadata['test_rows']:,} held-out records from the training split."
    )

st.markdown(
    "<div style='text-align:center;color:#8a96a6;font-size:.78rem;padding-top:1rem'>"
    "Salary estimates are for planning and comparison only.</div>",
    unsafe_allow_html=True,
)
