from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from salary_model import load_model_artifacts as load_salary_model_artifacts
from salary_model import predict_base_salary


st.set_page_config(
    page_title="Employee Pay | Workforce intelligence",
    page_icon="✳",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_FILE = Path(__file__).with_name("Employee_Salaries .csv")
INK = "#172B2A"
GREEN = "#147D64"
MINT = "#CDE9D8"
GOLD = "#E5A93D"
CORAL = "#D66E56"
PALETTE = [GREEN, GOLD, CORAL, "#718DC4", "#9A79B8", "#7DAA91", "#D68D42"]


@st.cache_data(show_spinner="Preparing the employee records…")
def load_data(path: str) -> tuple[pd.DataFrame, int, int, int]:
    raw = pd.read_csv(path)
    source_rows = len(raw)
    missing_grades = int(raw["Grade"].isna().sum())
    if raw["Grade"].isna().any():
        raw["Grade"] = raw["Grade"].fillna(raw["Grade"].mode().iloc[0])
    duplicate_rows = int(raw.duplicated().sum())
    cleaned = raw.drop_duplicates().copy()
    cleaned["Total_Compensation"] = (
        cleaned["Base_Salary"] + cleaned["Overtime_Pay"] + cleaned["Longevity_Pay"]
    )
    cleaned["Supplemental_Pay"] = cleaned["Overtime_Pay"] + cleaned["Longevity_Pay"]
    return cleaned, source_rows, duplicate_rows, missing_grades


@st.cache_resource(show_spinner="Loading the saved salary model…")
def load_model_artifacts():
    return load_salary_model_artifacts()


def money(value: float, decimals: int = 0) -> str:
    return f"${value:,.{decimals}f}"


def chart_layout(fig, height: int = 360):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=12, t=34, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=INK, size=12),
        title_font=dict(size=16, color=INK),
        legend_title_text="",
        hoverlabel=dict(bgcolor="white", font_size=12, font_family="Inter, sans-serif"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#DDE5E1", zeroline=False)
    fig.update_yaxes(gridcolor="#E9EFEC", zeroline=False)
    return fig


def show_chart(fig, key: str):
    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None,
        config={"displaylogo": False, "scrollZoom": True},
        key=key,
    )


st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp { background: #F5F7F4; color: #172B2A; }
      [data-testid="stSidebar"] { background: #EEF3EF; border-right: 1px solid #E1E8E3; }
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #425652; }
      h1, h2, h3 { font-family: 'Manrope', sans-serif !important; color: #172B2A; letter-spacing: -0.035em; }
      h1 { font-size: 2.5rem !important; font-weight: 800 !important; }
      h2 { font-size: 1.5rem !important; font-weight: 750 !important; }
      .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px; }
      div[data-testid="stMetric"] { background: #FFFFFF; border: 1px solid #E4EBE6; border-radius: 16px; padding: 18px 20px; box-shadow: 0 3px 14px rgba(24, 53, 41, .035); }
      div[data-testid="stMetricLabel"] { color: #71817B; font-size: .82rem; }
      div[data-testid="stMetricValue"] { color: #172B2A; font-family: 'Manrope', sans-serif; font-size: 1.8rem; font-weight: 750; }
      .eyebrow { color: #147D64; font-size: .76rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase; margin-bottom: .35rem; }
      .subhead { color: #697B77; font-size: 1.02rem; margin-top: -.55rem; margin-bottom: 1.4rem; }
      .insight-card { background: white; border: 1px solid #E4EBE6; border-radius: 16px; padding: 17px 20px; min-height: 112px; }
      .insight-label { color: #75837F; font-size: .75rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }
      .insight-value { color: #172B2A; font-family: 'Manrope', sans-serif; font-size: 1.3rem; font-weight: 750; margin: 6px 0 3px; }
      .insight-note { color: #697B77; font-size: .86rem; line-height: 1.4; }
      div[data-testid="stAlert"] { border-radius: 12px; }
      hr { border-color: #E2E9E4; }
      footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


if not DATA_FILE.exists():
    st.error(f"Could not find the dataset: {DATA_FILE.name}. Put it beside app.py and reload.")
    st.stop()

df, source_rows, duplicate_rows, missing_grades = load_data(str(DATA_FILE))


with st.sidebar:
    st.markdown("<div class='eyebrow'>Workforce intelligence</div>", unsafe_allow_html=True)
    st.title("Employee Pay")
    st.caption("A visual guide to public-sector salaries and pay components.")
    page = st.radio(
        "Explore",
        ["Overview", "Departments", "Pay structure", "Employee records", "Salary prediction"],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("#### Refine the view")
    dept_options = sorted(df["Department_Name"].dropna().unique().tolist())
    selected_depts = st.multiselect("Department", dept_options, placeholder="All departments")
    if selected_depts:
        division_options = sorted(df[df["Department_Name"].isin(selected_depts)]["Division"].dropna().unique())
    else:
        division_options = sorted(df["Division"].dropna().unique())
    selected_divisions = st.multiselect("Division", division_options, placeholder="All divisions")
    genders = sorted(df["Gender"].dropna().unique().tolist())
    selected_genders = st.multiselect("Gender", genders, placeholder="All genders")
    grades = sorted(df["Grade"].dropna().astype(str).unique().tolist())
    selected_grades = st.multiselect("Grade", grades, placeholder="All grades")
    salary_low, salary_high = float(df["Base_Salary"].min()), float(df["Base_Salary"].max())
    salary_range = st.slider(
        "Base salary range",
        min_value=salary_low,
        max_value=salary_high,
        value=(salary_low, salary_high),
        step=1000.0,
        format="$%0.0f",
    )
    st.divider()
    st.caption("Source: Employee Salaries CSV · Cleaned using the notebook’s deduplication and grade fill steps.")


filtered = df.copy()
if selected_depts:
    filtered = filtered[filtered["Department_Name"].isin(selected_depts)]
if selected_divisions:
    filtered = filtered[filtered["Division"].isin(selected_divisions)]
if selected_genders:
    filtered = filtered[filtered["Gender"].isin(selected_genders)]
if selected_grades:
    filtered = filtered[filtered["Grade"].astype(str).isin(selected_grades)]
filtered = filtered[filtered["Base_Salary"].between(*salary_range)]


st.markdown("<div class='eyebrow'>Montgomery County · Compensation snapshot</div>", unsafe_allow_html=True)
st.title(page)
st.markdown(
    f"<div class='subhead'>Explore {len(filtered):,} of {len(df):,} unique employee records. Filters apply across every view.</div>",
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning("No employee records match these filters. Widen or clear a filter to continue.")
    st.stop()


def metrics(data: pd.DataFrame):
    total_pay = data["Total_Compensation"].sum()
    overtime_share = data["Overtime_Pay"].sum() / total_pay if total_pay else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Employees", f"{len(data):,}", f"{data['Department_Name'].nunique()} departments")
    c2.metric("Avg. base salary", money(data["Base_Salary"].mean()), f"Median {money(data['Base_Salary'].median())}")
    c3.metric("Avg. total compensation", money(data["Total_Compensation"].mean()), "Base + overtime + longevity")
    c4.metric("Overtime share of pay", f"{overtime_share:.1%}", f"Avg. overtime {money(data['Overtime_Pay'].mean())}")


if page == "Overview":
    metrics(filtered)
    st.write("")
    a, b = st.columns([1.35, 1])
    with a:
        st.subheader("How pay is distributed")
        st.caption("Base salary by employee · dashed line marks the median")
        fig = px.histogram(
            filtered,
            x="Base_Salary",
            nbins=40,
            color_discrete_sequence=[GREEN],
            labels={"Base_Salary": "Annual base salary", "count": "Employees"},
            hover_data={"Base_Salary": ":$,.0f"},
        )
        fig.add_vline(x=filtered["Base_Salary"].median(), line_dash="dash", line_color=GOLD, annotation_text="Median")
        fig.update_traces(marker_line_width=0, opacity=0.88)
        chart_layout(fig, 390)
        fig.update_layout(bargap=0.08)
        show_chart(fig, "overview_distribution")
    with b:
        st.subheader("Average base salary by department")
        st.caption("Largest 10 departments in the current selection")
        top_depts = (
            filtered.groupby("Department_Name", as_index=False)
            .agg(Employees=("Base_Salary", "size"), Average=("Base_Salary", "mean"))
            .nlargest(10, "Employees")
            .sort_values("Average")
        )
        fig = px.bar(
            top_depts,
            x="Average",
            y="Department_Name",
            orientation="h",
            color="Average",
            color_continuous_scale=[MINT, GREEN],
            hover_data={"Employees": True, "Average": ":$,.0f"},
            labels={"Average": "Average base salary", "Department_Name": "Department"},
        )
        chart_layout(fig, 390)
        fig.update_layout(coloraxis_showscale=False)
        show_chart(fig, "overview_departments")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Pay components")
        st.caption("Average annual pay per employee in the current selection")
        parts = pd.DataFrame(
            {"Pay component": ["Base salary", "Overtime", "Longevity"],
             "Average amount": [filtered[c].mean() for c in ["Base_Salary", "Overtime_Pay", "Longevity_Pay"]]}
        )
        fig = px.bar(parts, x="Pay component", y="Average amount", color="Pay component",
                     color_discrete_sequence=[GREEN, GOLD, CORAL], text_auto="$.3s",
                     labels={"Average amount": "Average annual pay"})
        fig.update_traces(textposition="outside", cliponaxis=False, hovertemplate="%{x}<br>$%{y:,.0f}<extra></extra>")
        chart_layout(fig, 320)
        fig.update_layout(showlegend=False)
        show_chart(fig, "overview_pay_components")
    with right:
        st.subheader("Salary by gender")
        st.caption("Median and spread of base salaries · descriptive comparison")
        fig = px.box(filtered, x="Gender", y="Base_Salary", color="Gender", points="outliers",
                     color_discrete_sequence=[GREEN, CORAL],
                     labels={"Gender": "Gender", "Base_Salary": "Annual base salary"})
        chart_layout(fig, 320)
        fig.update_layout(showlegend=False)
        show_chart(fig, "overview_gender_box")

    top_department = filtered.groupby("Department_Name")["Base_Salary"].mean().sort_values(ascending=False)
    gender_means = filtered.groupby("Gender")["Base_Salary"].mean()
    gap = gender_means.max() - gender_means.min() if len(gender_means) > 1 else None
    insights = st.columns(3)
    with insights[0]:
        st.markdown("<div class='insight-card'><div class='insight-label'>Highest average department</div>" +
                    f"<div class='insight-value'>{top_department.index[0]}</div><div class='insight-note'>{money(top_department.iloc[0])} average base salary in this view</div></div>", unsafe_allow_html=True)
    with insights[1]:
        base_share = filtered["Base_Salary"].sum() / filtered["Total_Compensation"].sum()
        st.markdown("<div class='insight-card'><div class='insight-label'>Base pay's share</div>" +
                    f"<div class='insight-value'>{base_share:.1%}</div><div class='insight-note'>of combined base, overtime and longevity compensation</div></div>", unsafe_allow_html=True)
    with insights[2]:
        gap_copy = money(gap) if gap is not None else "—"
        note = "difference between gender averages; not adjusted for role or grade" if gap is not None else "select at least two gender groups to compare"
        st.markdown("<div class='insight-card'><div class='insight-label'>Average salary spread by gender</div>" +
                    f"<div class='insight-value'>{gap_copy}</div><div class='insight-note'>{note}</div></div>", unsafe_allow_html=True)

elif page == "Departments":
    metrics(filtered)
    st.write("")
    metric_name = st.selectbox("Rank departments by", ["Average base salary", "Median base salary", "Average total compensation", "Employee count"])
    agg = filtered.groupby("Department_Name").agg(
        Employees=("Base_Salary", "size"),
        **{"Average base salary": ("Base_Salary", "mean"), "Median base salary": ("Base_Salary", "median"),
           "Average total compensation": ("Total_Compensation", "mean")},
    ).reset_index()
    keep = agg[agg["Employees"] >= st.slider("Minimum employees per department", 1, max(1, int(agg["Employees"].max())), min(10, int(agg["Employees"].max())))]
    metric_column = "Employees" if metric_name == "Employee count" else metric_name
    ranking = keep.sort_values(metric_column, ascending=False)
    left, right = st.columns([1.2, .8])
    with left:
        st.subheader("Department ranking")
        fig = px.bar(ranking.head(20).sort_values(metric_column), x=metric_column, y="Department_Name", orientation="h",
                     color=metric_column, color_continuous_scale=[MINT, GREEN],
                     hover_data={"Employees": True}, labels={"Department_Name": "Department"})
        chart_layout(fig, max(400, min(720, len(ranking.head(20)) * 28)))
        fig.update_layout(coloraxis_showscale=False)
        show_chart(fig, "department_ranking")
    with right:
        st.subheader("Salary spread")
        box_data = filtered[filtered["Department_Name"].isin(ranking.head(12)["Department_Name"])]
        order = box_data.groupby("Department_Name")["Base_Salary"].median().sort_values().index.tolist()
        fig = px.box(box_data, x="Base_Salary", y="Department_Name", color="Department_Name", points=False,
                     category_orders={"Department_Name": order}, color_discrete_sequence=PALETTE,
                     labels={"Base_Salary": "Annual base salary", "Department_Name": "Department"})
        chart_layout(fig, max(400, min(720, len(order) * 30)))
        fig.update_layout(showlegend=False)
        show_chart(fig, "department_salary_spread")
    st.subheader("Department summary")
    st.dataframe(ranking, hide_index=True, use_container_width=True,
                 column_config={"Average base salary": st.column_config.NumberColumn(format="$%.0f"),
                                "Median base salary": st.column_config.NumberColumn(format="$%.0f"),
                                "Average total compensation": st.column_config.NumberColumn(format="$%.0f")})

elif page == "Pay structure":
    metrics(filtered)
    st.write("")
    component = st.radio("Compare", ["Base salary", "Overtime pay", "Longevity pay", "Total compensation"], horizontal=True)
    col_map = {"Base salary": "Base_Salary", "Overtime pay": "Overtime_Pay", "Longevity pay": "Longevity_Pay", "Total compensation": "Total_Compensation"}
    value_col = col_map[component]
    left, right = st.columns([1.15, .85])
    with left:
        st.subheader(f"{component} by grade")
        grade_summary = filtered.groupby("Grade", as_index=False).agg(Employees=(value_col, "size"), Average=(value_col, "mean"), Median=(value_col, "median"))
        max_grade_count = max(1, int(grade_summary["Employees"].max()))
        min_grade_n = st.slider("Hide grades with fewer than", 1, max_grade_count, min(5, max_grade_count), key="grade_min_count")
        grade_summary = grade_summary[grade_summary["Employees"] >= min_grade_n].sort_values("Average", ascending=False).head(25)
        fig = px.bar(grade_summary.sort_values("Average"), x="Average", y="Grade", orientation="h",
                     color="Average", color_continuous_scale=[MINT, GREEN], hover_data={"Employees": True, "Median": ":$,.0f"},
                     labels={"Average": f"Average {component.lower()}", "Grade": "Grade"})
        chart_layout(fig, max(380, min(680, len(grade_summary) * 28)))
        fig.update_layout(coloraxis_showscale=False)
        show_chart(fig, "grade_pay")
    with right:
        st.subheader("Supplemental pay distribution")
        st.caption("Overtime + longevity, with employees grouped by gender")
        fig = px.violin(filtered, x="Gender", y="Supplemental_Pay", color="Gender", box=True, points=False,
                        color_discrete_sequence=[GREEN, CORAL], labels={"Supplemental_Pay": "Overtime + longevity pay"})
        chart_layout(fig, 400)
        fig.update_layout(showlegend=False)
        show_chart(fig, "supplemental_violin")
    left2, right2 = st.columns(2)
    with left2:
        st.subheader("Base salary and overtime")
        st.caption("Each point is one employee; hover for grade and division.")
        scatter_data = filtered if len(filtered) <= 3500 else filtered.sample(3500, random_state=42)
        fig = px.scatter(scatter_data, x="Base_Salary", y="Overtime_Pay", color="Gender", symbol="Gender",
                         hover_data={"Grade": True, "Division": True, "Total_Compensation": ":$,.0f"},
                         color_discrete_sequence=[GREEN, CORAL], opacity=.58,
                         labels={"Base_Salary": "Annual base salary", "Overtime_Pay": "Annual overtime pay"})
        chart_layout(fig, 390)
        show_chart(fig, "pay_scatter")
    with right2:
        st.subheader("Pay composition")
        totals = pd.DataFrame({"Component": ["Base salary", "Overtime", "Longevity"],
                               "Total": [filtered[c].sum() for c in ["Base_Salary", "Overtime_Pay", "Longevity_Pay"]]})
        fig = px.pie(totals, names="Component", values="Total", hole=.62,
                     color="Component", color_discrete_sequence=[GREEN, GOLD, CORAL])
        fig.update_traces(textposition="inside", textinfo="percent", hole=0.62)
        fig.update_traces(hovertemplate="%{label}<br>$%{value:,.0f} (%{percent})<extra></extra>")
        chart_layout(fig, 390)
        fig.add_annotation(text=f"{money(filtered['Total_Compensation'].sum() / 1_000_000, 1)}M<br><sup>Total pay</sup>",
                           x=.5, y=.5, showarrow=False, font=dict(size=18, color=INK))
        show_chart(fig, "pay_composition")

elif page == "Employee records":
    metrics(filtered)
    st.write("")
    st.subheader("Search and inspect records")
    search = st.text_input("Search department, division, grade or gender", placeholder="Try ‘Police’, ‘M3’ or ‘F’")
    records = filtered.copy()
    if search.strip():
        mask = records[["Department_Name", "Division", "Grade", "Gender"]].astype(str).apply(
            lambda col: col.str.contains(search.strip(), case=False, regex=False)
        ).any(axis=1)
        records = records[mask]
    st.caption(f"Showing {len(records):,} records · download respects your filters and search")
    display = records[["Department_Name", "Division", "Gender", "Grade", "Base_Salary", "Overtime_Pay", "Longevity_Pay", "Total_Compensation"]]
    st.dataframe(display, hide_index=True, use_container_width=True, height=520,
                 column_config={"Base_Salary": st.column_config.NumberColumn("Base salary", format="$%.2f"),
                                "Overtime_Pay": st.column_config.NumberColumn("Overtime", format="$%.2f"),
                                "Longevity_Pay": st.column_config.NumberColumn("Longevity", format="$%.2f"),
                                "Total_Compensation": st.column_config.NumberColumn("Total compensation", format="$%.2f")})
    st.download_button("Download filtered records (CSV)", records.to_csv(index=False).encode("utf-8"),
                        file_name="filtered_employee_salaries.csv", mime="text/csv", type="primary")
    with st.expander("Data preparation notes"):
        st.write(f"The source file contains **{source_rows:,}** rows. The analysis removes **{duplicate_rows:,}** duplicate rows, leaving **{len(df):,}** unique records.")
        st.write(f"There were **{missing_grades}** missing grade values; they were filled with the most frequent grade, following the notebook’s preprocessing step. Salary and pay fields had no missing values.")
        st.write("Total compensation is calculated as base salary + overtime pay + longevity pay. The source contains no employee names or time dimension, so records are shown without person-level identifiers or trends over time.")

elif page == "Salary prediction":
    metrics(filtered)
    st.write("")
    st.subheader("Employee salary prediction")
    st.markdown("Choose a model and enter employee/job/pay details to estimate **base salary**. The models are trained with the notebook’s 80/20 split and preprocessing sequence.")
    try:
        salary_models, salary_scaler, model_metadata = load_model_artifacts()
    except Exception as exc:
        st.error(f"Could not load trained model files: {exc}. Run `python train_models.py` to create them.")
        st.stop()

    model_metrics = pd.DataFrame([
        {"Model": model_name, "R²": scores["r2"], "Mean absolute error": scores["mae"]}
        for model_name, scores in model_metadata["metrics"].items()
    ])
    left, right = st.columns([.8, 1.2])
    with left:
        st.dataframe(model_metrics, hide_index=True, use_container_width=True,
                     column_config={"R²": st.column_config.NumberColumn(format="%.4f"),
                                    "Mean absolute error": st.column_config.NumberColumn(format="$%.0f")})
        mae_by_model = model_metrics.set_index("Model")["Mean absolute error"]
        if "Linear Regression" in mae_by_model and "Random Forest" in mae_by_model:
            improvement = 1 - mae_by_model["Random Forest"] / mae_by_model["Linear Regression"]
            st.metric("Random Forest MAE improvement", f"{improvement:.1%}", "vs Linear Regression")
    with right:
        st.subheader("Test-set performance")
        r2_col, mae_col = st.columns(2)
        with r2_col:
            fig = px.bar(model_metrics, x="Model", y="R²", color="Model", text="R²",
                         color_discrete_sequence=["#718DC4", GREEN])
            fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            chart_layout(fig, 320)
            fig.update_layout(showlegend=False, yaxis_title="R²", xaxis_title="")
            show_chart(fig, "model_r2")
        with mae_col:
            fig = px.bar(model_metrics, x="Model", y="Mean absolute error", color="Model", text="Mean absolute error",
                         color_discrete_sequence=["#718DC4", GREEN])
            fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
            chart_layout(fig, 320)
            fig.update_layout(showlegend=False, yaxis_title="Mean absolute error ($)", xaxis_title="")
            show_chart(fig, "model_mae")
    st.caption(f"Evaluation uses {model_metadata['test_rows']:,} held-out records from a fixed 80/20 split (random state 42). Compare models within each metric; R² and MAE have different units.")

    st.divider()
    st.subheader("Random Forest salary estimate")
    st.caption("Both models are trained and compared above. Predictions use Random Forest because it performed better on the notebook’s holdout data. Inputs follow the notebook’s Grade encoding, one-hot category columns, and training-fitted scaler.")
    prediction_department = st.selectbox("Department", sorted(df["Department_Name"].unique()), key="prediction_department")
    prediction_divisions = sorted(df.loc[df["Department_Name"] == prediction_department, "Division"].unique())
    prediction_division = st.selectbox("Division", prediction_divisions, key="prediction_division")
    p1, p2, p3 = st.columns(3)
    with p1:
        prediction_gender = st.selectbox("Gender", sorted(df["Gender"].unique()), key="prediction_gender")
    with p2:
        prediction_grade = st.selectbox("Grade", sorted(df["Grade"].astype(str).unique()), key="prediction_grade")
    with p3:
        prediction_overtime = st.number_input(
            "Annual overtime pay",
            min_value=0.0,
            max_value=float(df["Overtime_Pay"].max()),
            value=float(df["Overtime_Pay"].median()),
            step=500.0,
            format="%.2f",
        )
    prediction_longevity = st.number_input(
        "Annual longevity pay",
        min_value=0.0,
        max_value=float(df["Longevity_Pay"].max()),
        value=float(df["Longevity_Pay"].median()),
        step=100.0,
        format="%.2f",
    )
    if st.button("Predict base salary", type="primary", key="predict_salary"):
        try:
            predicted_salary = predict_base_salary(
                df,
                salary_models["Random Forest"],
                salary_scaler,
                model_metadata,
                prediction_department,
                prediction_division,
                prediction_gender,
                prediction_grade,
                prediction_overtime,
                prediction_longevity,
            )
            st.metric("Random Forest estimated base salary", money(predicted_salary))
            st.caption(
                f"With the entered supplemental pay, model-estimated total compensation is "
                f"{money(predicted_salary + prediction_overtime + prediction_longevity)}. "
                "This is a model estimate, not an official salary determination."
            )
        except Exception as exc:
            st.error(f"Could not load or run the saved model: {exc}")

st.divider()
st.caption("Compensation figures are descriptive summaries of the supplied records. Differences reflect the selected mix of departments, divisions, grades and pay components.")
