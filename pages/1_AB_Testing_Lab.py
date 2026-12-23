import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import scipy.stats as stats
import streamlit as st

st.set_page_config(page_title="A/B Testing Lab", page_icon="🧪", layout="wide")
st.title("Experimental A/B Testing & Sample Power Lab")
st.caption("Frequentist Hypothesis Testing, Uplift Estimation & Confidence Intervals")

# ---------------------------------------------------------
# 1. SIDEBAR CONTROLS & DATA MODE
# ---------------------------------------------------------
with st.sidebar:
    st.header("Experiment Parameters")
    mode = st.radio("Input Mode", ["Summary Metrics / Simulator", "Upload User-Level CSV"], horizontal=True)

    if mode == "Summary Metrics / Simulator":
        n_ctrl = st.number_input("Control Sample Size (N₀)", min_value=50, value=5000, step=100)
        conv_ctrl = st.number_input("Control Conversions", min_value=1, max_value=n_ctrl, value=600, step=10)
        n_treat = st.number_input("Treatment Sample Size (N₁)", min_value=50, value=5000, step=100)
        conv_treat = st.number_input("Treatment Conversions", min_value=1, max_value=n_treat, value=685, step=10)
    else:
        uploaded = st.file_uploader("Upload CSV (columns: group, converted)", type=["csv"])
        if uploaded:
            ab_df = pd.read_csv(uploaded)
            summary = ab_df.groupby("group")["converted"].agg(["count", "sum"])
            n_ctrl, conv_ctrl = int(summary.iloc[0]["count"]), int(summary.iloc[0]["sum"])
            n_treat, conv_treat = int(summary.iloc[1]["count"]), int(summary.iloc[1]["sum"])
        else:
            st.info("Using default experiment counts until CSV is uploaded.")
            n_ctrl, conv_ctrl, n_treat, conv_treat = 5000, 600, 5000, 685

    alpha = st.select_slider("Significance Level (α)", options=[0.10, 0.05, 0.01], value=0.05)

# ---------------------------------------------------------
# 2. TWO-PROPORTION Z-TEST CALCULATIONS
# ---------------------------------------------------------
p0 = conv_ctrl / n_ctrl
p1 = conv_treat / n_treat
abs_lift = p1 - p0
rel_lift = (abs_lift / p0) * 100

p_pool = (conv_ctrl + conv_treat) / (n_ctrl + n_treat)
se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_ctrl + 1 / n_treat))
z_stat = abs_lift / se_pool
p_val = 2 * (1 - stats.norm.cdf(abs(z_stat)))

se_unpooled = np.sqrt((p0 * (1 - p0) / n_ctrl) + (p1 * (1 - p1) / n_treat))
z_crit = stats.norm.ppf(1 - alpha / 2)
ci_low = abs_lift - z_crit * se_unpooled
ci_high = abs_lift + z_crit * se_unpooled

# ---------------------------------------------------------
# 3. KPI HEADER
# ---------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("Control Rate (p₀)", f"{p0:.2%}", f"N = {n_ctrl:,}")
k2.metric("Treatment Rate (p₁)", f"{p1:.2%}", f"{abs_lift*100:+.2f} pp ({rel_lift:+.1f}%)")
k3.metric("Z-Statistic / p-Value", f"{p_val:.4f}", f"z = {z_stat:.2f}")
k4.metric(
    "Decision Verdict",
    "Statistically Significant" if p_val < alpha else "Inconclusive",
    f"α = {alpha}",
)

# ---------------------------------------------------------
# 4. VISUALIZATION: RATES & UPLIFT CONFIDENCE INTERVAL
# ---------------------------------------------------------
c1, c2 = st.columns(2)

with c1:
    res_df = pd.DataFrame({
        "Group": ["Control", "Treatment"],
        "Rate (%)": [p0 * 100, p1 * 100],
        "Error (%)": [z_crit * np.sqrt(p0 * (1 - p0) / n_ctrl) * 100, z_crit * np.sqrt(p1 * (1 - p1) / n_treat) * 100],
    })
    fig_bar = px.bar(
        res_df,
        x="Group",
        y="Rate (%)",
        error_y="Error (%)",
        color="Group",
        title=f"Conversion Rate with {int((1-alpha)*100)}% Confidence Intervals",
        text_auto=".2f",
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with c2:
    fig_ci = go.Figure()
    fig_ci.add_trace(go.Scatter(
        x=[abs_lift * 100],
        y=["Treatment Uplift (pp)"],
        error_x=dict(
            type="data",
            symmetric=False,
            array=[(ci_high - abs_lift) * 100],
            arrayminus=[(abs_lift - ci_low) * 100],
            thickness=3,
            width=10,
        ),
        mode="markers",
        marker=dict(size=14, color="#00CC96" if p_val < alpha else "#EF553B"),
    ))
    fig_ci.add_vline(x=0, line_dash="dash", line_color="gray", annotation_text="Null Effect (0 pp)")
    fig_ci.update_layout(
        title=f"Absolute Lift Confidence Interval [{ci_low*100:.2f} pp, {ci_high*100:.2f} pp]",
        xaxis_title="Percentage Point Difference (pp)",
        height=400,
    )
    st.plotly_chart(fig_ci, use_container_width=True)
