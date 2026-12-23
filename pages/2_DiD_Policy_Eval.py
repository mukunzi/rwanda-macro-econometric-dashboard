import numpy as np
import pandas as pd
import plotly.express as px
import statsmodels.formula.api as smf
import streamlit as st

st.set_page_config(page_title="Difference-in-Differences (DiD)", page_icon="⚖️", layout="wide")
st.title("Difference-in-Differences (DiD) Causal Impact Studio")
st.caption("Quasi-Experimental Policy Evaluation, Parallel Trends Check & ATT Estimation")

# ---------------------------------------------------------
# 1. BENCHMARK PANEL DATA GENERATOR
# ---------------------------------------------------------
@st.cache_data
def generate_did_panel(true_att: float = 4.5) -> pd.DataFrame:
    np.random.seed(101)
    periods = list(range(2019, 2027))
    units_per_group = 30
    rows = []

    for unit_id in range(1, units_per_group * 2 + 1):
        treat = 1 if unit_id > units_per_group else 0
        unit_fe = np.random.normal(0, 2.0)
        for yr in periods:
            post = 1 if yr >= 2023 else 0
            time_trend = 1.2 * (yr - 2019)
            outcome = (
                50.0
                + 5.0 * treat
                + time_trend
                + (true_att * treat * post)
                + unit_fe
                + np.random.normal(0, 1.8)
            )
            rows.append({
                "Unit_ID": f"Entity_{unit_id:02d}",
                "Year": yr,
                "Group": "Treatment" if treat == 1 else "Control",
                "Treat": treat,
                "Post": post,
                "Outcome": round(outcome, 2),
            })
    return pd.DataFrame(rows)

# ---------------------------------------------------------
# 2. SIDEBAR CONTROLS
# ---------------------------------------------------------
with st.sidebar:
    st.header("DiD Design Controls")
    sim_att = st.slider("Simulated True Policy Effect (ATT)", -5.0, 10.0, 4.5, step=0.5)
    intervention_year = st.selectbox("Policy Implementation Year", [2022, 2023, 2024], index=1)

df = generate_did_panel(true_att=sim_att)
df["Post"] = (df["Year"] >= intervention_year).astype(int)
df["Treat_x_Post"] = df["Treat"] * df["Post"]

# ---------------------------------------------------------
# 3. ECONOMETRIC ESTIMATION (CLUSTERED SE BY UNIT)
# ---------------------------------------------------------
model = smf.ols("Outcome ~ Treat + Post + Treat_x_Post", data=df).fit(
    cov_type="cluster", cov_kwds={"groups": df["Unit_ID"]}
)

att_est = model.params["Treat_x_Post"]
att_se = model.bse["Treat_x_Post"]
att_pval = model.pvalues["Treat_x_Post"]
ci_low, ci_high = model.conf_int().loc["Treat_x_Post"]

# ---------------------------------------------------------
# 4. EXECUTIVE KPI SUMMARY
# ---------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Estimated ATT (β₃)", f"{att_est:+.2f}", f"SE: {att_se:.2f} (Clustered)")
k2.metric("95% Confidence Interval", f"[{ci_low:.2f}, {ci_high:.2f}]")
k3.metric("p-Value (ATT = 0)", f"{att_pval:.4f}", "Significant" if att_pval < 0.05 else "Not Significant")
k4.metric("Panel Observations", f"{len(df):,}", f"{df['Unit_ID'].nunique()} Entities")

# ---------------------------------------------------------
# 5. PARALLEL TRENDS & REGRESSION TABLE
# ---------------------------------------------------------
c_chart, c_reg = st.columns([3, 2])

with c_chart:
    trends = df.groupby(["Year", "Group"], as_index=False)["Outcome"].mean()
    fig_trends = px.line(
        trends,
        x="Year",
        y="Outcome",
        color="Group",
        markers=True,
        title="Parallel Trends & Post-Intervention Divergence",
    )
    fig_trends.add_vline(
        x=intervention_year - 0.5,
        line_dash="dash",
        line_color="yellow",
        annotation_text="Policy Launch",
    )
    st.plotly_chart(fig_trends, use_container_width=True)

with c_reg:
    st.subheader("Canonical 2×2 DiD Regression")
    reg_table = pd.DataFrame({
        "Coef": model.params.round(3),
        "Clustered SE": model.bse.round(3),
        "t-Stat": model.tvalues.round(2),
        "p-Value": model.pvalues.round(4),
    })
    st.dataframe(reg_table, use_container_width=True)
    st.info(
        "**Identification Assumption:** Parallel trends hold if Treatment and Control trajectories "
        f"move in tandem prior to {intervention_year}."
    )
