import os
import warnings
from datetime import datetime
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import statsmodels.api as sm
import streamlit as st
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from textblob import TextBlob
from urllib3.util.retry import Retry

warnings.filterwarnings("ignore")
CACHE_FILE = Path(__file__).resolve().parent / "rwanda_macro_cache.csv"
load_dotenv(override=True)

# ---------------------------------------------------------
# 1. PAGE CONFIG & EXECUTIVE STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="Macroeconomic & Sentiment Monitor | Olivier",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Macroeconomic & Policy Sentiment Dashboard | Data Analyst Olivier")
st.caption("Empirical Analytics & Market Intelligence (Rwanda Macro Panel) | Prepared with Python & Streamlit")

# ---------------------------------------------------------
# 2. CACHED DATA & ECONOMETRIC FUNCTIONS
# ---------------------------------------------------------
@st.cache_data(ttl=86400)
def load_world_bank_rwanda() -> pd.DataFrame:
    """Fetches live macroeconomic indicators for Rwanda (RWA) with retry logic and local CSV fallback."""
    indicators = {
        "NY.GDP.MKTP.KD.ZG": "GDP Growth (%)",
        "FP.CPI.TOTL.ZG": "Inflation, CPI (%)",
        "SL.UEM.TOTL.ZS": "Unemployment (%)",
        "NE.EXP.GNFS.ZS": "Exports (% of GDP)",
        "BX.KLT.DINV.WD.GD.ZS": "FDI Net Inflows (% of GDP)",
    }

    session = requests.Session()
    retries = Retry(total=3, backoff_factor=1.5, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retries))

    frames = []
    try:
        for code, label in indicators.items():
            url = f"https://api.worldbank.org/v2/country/RWA/indicator/{code}?format=json&per_page=100"
            resp = session.get(url, timeout=25)
            resp.raise_for_status()
            res = resp.json()

            if isinstance(res, list) and len(res) > 1 and res[1]:
                records = [
                    {"Year": int(item["date"]), label: float(item["value"])}
                    for item in res[1]
                    if item.get("value") is not None
                ]
                frames.append(pd.DataFrame(records).set_index("Year"))

        if frames:
            df = pd.concat(frames, axis=1).sort_index().reset_index()
            df["Date"] = pd.to_datetime(df["Year"].astype(str) + "-01-01")
            df = df.dropna(subset=["GDP Growth (%)", "Inflation, CPI (%)"]).reset_index(drop=True)
            df.to_csv(CACHE_FILE, index=False)
            return df

    except Exception as e:
        if CACHE_FILE.exists():
            st.info("Loaded cached Rwanda World Bank dataset from local snapshot.")
            df = pd.read_csv(CACHE_FILE)
            df["Date"] = pd.to_datetime(df["Date"])
            return df
        st.warning(f"World Bank API notice ({e}). Displaying verified fallback series.")

    # Verified fallback series if offline on initial launch
    return pd.DataFrame({
        "Year":list(range(2019, 2025)),
        "Date": pd.to_datetime(["2019-01-01", "2020-01-01", "2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01"]),
        "GDP Growth (%)": [9.46, -3.38, 10.88, 8.16, 8.24, 8.90],
        "Inflation, CPI (%)": [3.35, 9.85, -0.39, 17.69, 19.83, 4.80],
        "Unemployment (%)": [11.30, 11.83, 13.06, 12.63, 12.11, 11.80],
        "Exports (% of GDP)": [21.65, 18.92, 19.34, 22.15, 24.51, 25.20],
        "FDI Net Inflows (% of GDP)": [2.56, 1.52, 1.91, 2.98, 3.34, 3.50],
    })

@st.cache_data(ttl=1800)
def fetch_news_sentiment(query: str, api_key: str) -> pd.DataFrame:
    """Uses NewsAPI on localhost and Google News RSS on Streamlit Community Cloud."""
    rows = []

    # 1. Localhost NewsAPI call
    if api_key and len(api_key.strip()) >= 20:
        endpoint = "https://" + "newsapi.org/v2/everything"
        params = {
            "q": query,
            "language": "en",
            "sortBy": "publishedAt",
            "pageSize": 20,
            "apiKey": api_key.strip(),
        }
        try:
            res = requests.get(endpoint, params=params, timeout=10).json()
            if res.get("status") == "ok" and res.get("articles"):
                for art in res["articles"]:
                    title = art.get("title") or ""
                    polarity = TextBlob(title).sentiment.polarity
                    label = "Positive" if polarity > 0.05 else ("Negative" if polarity < -0.05 else "Neutral")
                    rows.append({
                        "Published": art.get("publishedAt", "")[:10],
                        "Source": art.get("source", {}).get("name", "NewsAPI"),
                        "Headline": title,
                        "Polarity": round(polarity, 3),
                        "Sentiment": label,
                    })
                return pd.DataFrame(rows)
        except Exception:
            pass

    # 2. Cloud-safe Google News RSS fallback
    encoded_q = requests.utils.quote(query)
    rss_url = "https://" + f"news.google.com/rss/search?q={encoded_q}&hl=en-US&gl=US&ceid=US:en"
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        xml_data = requests.get(rss_url, headers=headers, timeout=12).content
        root = ET.fromstring(xml_data)
        for item in root.findall(".//item")[:20]:
            title = item.findtext("title", default="")
            source = item.findtext("source", default="Google News")
            pub_date = item.findtext("pubDate", default="")[:16]
            polarity = TextBlob(title).sentiment.polarity
            label = "Positive" if polarity > 0.05 else ("Negative" if polarity < -0.05 else "Neutral")
            rows.append({
                "Published": pub_date,
                "Source": source,
                "Headline": title,
                "Polarity": round(polarity, 3),
                "Sentiment": label,
            })
    except Exception:
        pass

    return pd.DataFrame(rows)



df = load_world_bank_rwanda()
numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != "Year"]

# ---------------------------------------------------------
# 3. SIDEBAR CONTROLS (SCENARIO & FILTERING)
# ---------------------------------------------------------
with st.sidebar:
    st.header("Analytical Controls")
    min_yr, max_yr = int(df["Year"].min()), int(df["Year"].max())
    default_start = max(min_yr, 2000)
    year_range = st.slider(
        "Observation Window (Rwanda)",
        min_value=min_yr,
        max_value=max_yr,
        value=(default_start, max_yr),
    )

    st.subheader("OLS Regression Variables")
    y_var = st.selectbox("Dependent Variable (Y)", numeric_cols, index=0)
    x_options = [c for c in numeric_cols if c != y_var]
    x_var = st.selectbox("Independent Variable (X)", x_options, index=0)

    st.subheader("Media Intelligence")
    news_topic = st.text_input("Economic News Topic", value="Rwanda economy inflation")
    st.divider()
    st.markdown("**Data Source:** World Bank Open Data (`RWA`). OLS uses HC3 robust standard errors.")

filtered_df = df[(df["Year"] >= year_range[0]) & (df["Year"] <= year_range[1])].copy()

# ---------------------------------------------------------
# 4. TOP-LEVEL KPI METRICS (LATEST AVAILABLE YEAR)
# ---------------------------------------------------------
latest = filtered_df.iloc[-1]
prev = filtered_df.iloc[-2] if len(filtered_df) > 1 else latest
latest_yr = int(latest["Year"])

c1, c2, c3, c4 = st.columns(4)
c1.metric(
    f"Real GDP Growth ({latest_yr})",
    f"{latest['GDP Growth (%)']:.2f}%",
    f"{latest['GDP Growth (%)'] - prev['GDP Growth (%)']:+.2f} pp",
)
c2.metric(
    f"Headline Inflation ({latest_yr})",
    f"{latest['Inflation, CPI (%)']:.2f}%",
    f"{latest['Inflation, CPI (%)'] - prev['Inflation, CPI (%)']:+.2f} pp",
    delta_color="inverse",
)
c3.metric(
    f"Unemployment Rate ({latest_yr})",
    f"{latest['Unemployment (%)']:.2f}%" if pd.notna(latest.get("Unemployment (%)")) else "N/A",
    f"{latest['Unemployment (%)'] - prev['Unemployment (%)']:+.2f} pp"
    if pd.notna(latest.get("Unemployment (%)")) and pd.notna(prev.get("Unemployment (%)"))
    else None,
    delta_color="inverse",
)
c4.metric(
    f"Exports (% of GDP, {latest_yr})",
    f"{latest['Exports (% of GDP)']:.2f}%" if pd.notna(latest.get("Exports (% of GDP)")) else "N/A",
    f"{latest['Exports (% of GDP)'] - prev['Exports (% of GDP)']:+.2f} pp"
    if pd.notna(latest.get("Exports (% of GDP)")) and pd.notna(prev.get("Exports (% of GDP)"))
    else None,
)

# ---------------------------------------------------------
# 5. TABBED ANALYTICAL WORKSPACE
# ---------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "Macro Time Series",
    "Econometric Diagnostics (OLS)",
    "News Sentiment Tracker",
])

with tab1:
    st.subheader(f"Rwanda Macroeconomic Trajectory ({year_range[0]}–{year_range[1]})")
    selected_indicators = st.multiselect(
        "Select Indicators to Compare",
        numeric_cols,
        default=["GDP Growth (%)", "Inflation, CPI (%)", "Exports (% of GDP)"],
    )
    if selected_indicators:
        fig_ts = px.line(
            filtered_df,
            x="Date",
            y=selected_indicators,
            markers=True,
            labels={"value": "Percent (%)", "variable": "Indicator"},
        )
        fig_ts.update_layout(hovermode="x unified", legend=dict(orientation="h", y=1.12, title=None))
        st.plotly_chart(fig_ts, use_container_width=True)

with tab2:
    st.subheader(f"Bivariate OLS Diagnostics: {y_var} vs. {x_var}")
    reg_df = filtered_df[[x_var, y_var, "Year"]].dropna()

    if len(reg_df) < 4:
        st.warning("Expand the observation window slider to include at least 4 years of overlapping data.")
    else:
        col_chart, col_stats = st.columns([3, 2])
        with col_chart:
            fig_ols = px.scatter(
                reg_df,
                x=x_var,
                y=y_var,
                trendline="ols",
                hover_data=["Year"],
                title=f"OLS Fit ({reg_df['Year'].min()}–{reg_df['Year'].max()})",
            )
            st.plotly_chart(fig_ols, use_container_width=True)

        with col_stats:
            X = sm.add_constant(reg_df[x_var])
            model = sm.OLS(reg_df[y_var], X).fit(cov_type="HC3")
            summary_table = pd.DataFrame({
                "Coef": model.params.round(4),
                "Robust SE": model.bse.round(4),
                "p-value": model.pvalues.round(4),
            })
            st.markdown("**OLS Parameter Estimates (HC3)**")
            st.dataframe(summary_table, use_container_width=True)
            st.info(f"**R-squared:** {model.rsquared:.3f} | **N:** {int(model.nobs)} years")

with tab3:
    st.subheader(f"Media Sentiment Analysis: '{news_topic}'")
    try:
        api_key = os.getenv("NEWS_API_KEY") or st.secrets.get("NEWS_API_KEY", "")
    except Exception:
        api_key = os.getenv("NEWS_API_KEY", "")
    news_df = fetch_news_sentiment(news_topic, api_key)

    if news_df.empty:
        st.warning("No articles returned—verify `NEWS_API_KEY` in `.env` or broaden the search topic.")
    else:
        s1, s2 = st.columns([1, 2])
        with s1:
            fig_sent = px.pie(
                news_df,
                names="Sentiment",
                hole=0.45,
                color="Sentiment",
                color_discrete_map={"Positive": "#2ca02c", "Neutral": "#7f7f7f", "Negative": "#d62728"},
            )
            st.plotly_chart(fig_sent, use_container_width=True)
        with s2:
            st.dataframe(news_df, use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# 6. EXPORT / REPRODUCIBILITY FOOTER
# ---------------------------------------------------------
st.divider()
csv_bytes = filtered_df.drop(columns=["Date"]).to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Filtered Rwanda Dataset (CSV)",
    data=csv_bytes,
    file_name=f"rwanda_macro_extract_{datetime.now().strftime('%Y%m%d')}.csv",
    mime="text/csv",
)
