import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from datetime import datetime

# -----------------------------
# App Config
# -----------------------------
st.set_page_config(page_title="Ketarth Data Insights • Marico Demo", page_icon="📊", layout="wide")
st.title("📊 Marico Demo Dashboard — Ketarth Data Insights")
st.caption("End-to-end analytics: Business Performance • Consumer Insights • Predictive Forecasting")

# -----------------------------
# Helper Functions
# -----------------------------
def kpi_card(label, value, help_text=None):
    """Render a single KPI card using metric with optional help text."""
    st.metric(label, value)
    if help_text:
        st.caption(help_text)


def compute_cagr(first_value: float, last_value: float, periods: int) -> float:
    if first_value <= 0 or periods <= 0:
        return np.nan
    return (last_value / first_value) ** (1 / periods) - 1


def pct(n):
    try:
        return f"{n*100:.1f}%"
    except Exception:
        return "-"


def format_cr(n):
    try:
        return f"₹{n:,.0f} Cr"
    except Exception:
        return "-"


def linear_forecast(series: pd.Series, periods_ahead: int = 4):
    """
    Simple linear regression-based forecast on equally spaced time periods.
    Returns forecast values and a naive confidence interval using residual std.
    """
    y = series.values.astype(float)
    t = np.arange(len(y))
    # Fit y = a*t + b
    a, b = np.polyfit(t, y, 1)
    y_hat = a * t + b
    residuals = y - y_hat
    std = residuals.std(ddof=1) if len(residuals) > 1 else 0

    t_future = np.arange(len(y), len(y) + periods_ahead)
    y_future = a * t_future + b

    return y_future, std


def stacked_bar(df, x, y_fields, y_titles, title):
    data = df.melt(id_vars=[x], value_vars=y_fields, var_name="Category", value_name="Value")
    chart = (
        alt.Chart(data)
        .mark_bar()
        .encode(
            x=alt.X(f"{x}:O", title=x),
            y=alt.Y("Value:Q", stack="normalize", axis=alt.Axis(format="%")),
            color=alt.Color("Category:N", legend=alt.Legend(title="Category", orient="bottom")),
            tooltip=[x, "Category", alt.Tooltip("Value:Q", format=".1%")],
        )
        .properties(height=320, title=title)
    )
    # Rename categories in legend
    for old, new in zip(y_fields, y_titles):
        data.loc[data["Category"] == old, "Category"] = new
    return chart


# -----------------------------
# Dummy/Public-like Data (Editable)
# -----------------------------
# Financials (FY 2019–2024)
fin = pd.DataFrame(
    {
        "Year": [2019, 2020, 2021, 2022, 2023, 2024],
        "Revenue_Cr": [7500, 8200, 8900, 9500, 10200, 11000],
        "Profit_Cr": [1200, 1350, 1400, 1600, 1750, 1950],
        # Product mix as proportions
        "Hair_Oil": [0.55, 0.54, 0.53, 0.52, 0.50, 0.49],
        "Foods": [0.20, 0.22, 0.23, 0.24, 0.25, 0.27],
        "Personal_Care": [0.15, 0.14, 0.14, 0.14, 0.15, 0.14],
        "Other": [0.10, 0.10, 0.10, 0.10, 0.10, 0.10],
    }
)

# Consumer Sentiment (Dummy)
sentiment = pd.DataFrame(
    {
        "Product": ["Parachute", "Saffola", "Livon"],
        "Positive": [0.72, 0.68, 0.65],
        "Neutral": [0.15, 0.18, 0.20],
        "Negative": [0.13, 0.14, 0.15],
        "Keywords": [
            {"smell": 58, "quality": 73, "hair": 65, "price": 21, "packaging": 17},
            {"health": 62, "taste": 57, "price": 49, "light": 23, "cooking": 19},
            {"frizz": 48, "shine": 41, "packaging": 32, "price": 27, "smooth": 22},
        ],
    }
)

# Quarterly revenue (2023–2024)
qr = pd.DataFrame(
    {
        "Quarter": ["Q1 2023", "Q2 2023", "Q3 2023", "Q4 2023", "Q1 2024", "Q2 2024", "Q3 2024", "Q4 2024"],
        "Revenue_Cr": [2300, 2450, 2550, 2900, 2700, 2850, 3000, 3200],
    }
)

# -----------------------------
# Sidebar — Data Upload & Assumptions
# -----------------------------
st.sidebar.header("🔧 Configure Demo")
st.sidebar.write("Upload your own CSVs to replace dummy data (optional). Expected schemas are shown in code comments.")

# Uploaders
fin_file = st.sidebar.file_uploader("Financials CSV (Year, Revenue_Cr, Profit_Cr, Hair_Oil, Foods, Personal_Care, Other)", type=["csv"]) 
if fin_file is not None:
    fin = pd.read_csv(fin_file)

qr_file = st.sidebar.file_uploader("Quarterly Revenue CSV (Quarter, Revenue_Cr)", type=["csv"]) 
if qr_file is not None:
    qr = pd.read_csv(qr_file)

sent_file = st.sidebar.file_uploader("Sentiment CSV (Product, Positive, Neutral, Negative)", type=["csv"]) 
if sent_file is not None:
    # For keywords you can add a separate uploader; keeping simple here
    sentiment = pd.read_csv(sent_file)

st.sidebar.divider()

st.sidebar.subheader("Assumptions for Margin Scenario")
cogs_pct = st.sidebar.slider("COGS as % of Revenue", 30, 75, 55, step=1)
rm_share_of_cogs = st.sidebar.slider("Raw Material share of COGS (%)", 30, 90, 60, step=1)
rm_shock = st.sidebar.slider("Raw Material cost change (%)", -20, 30, 10, step=1)

st.sidebar.caption("These assumptions drive the margin impact model on the Forecast tab.")

# -----------------------------
# Tabs
# -----------------------------
perf_tab, consumer_tab, forecast_tab = st.tabs(["🏢 Business Performance", "🛒 Consumer Insights", "🔮 Forecasting & Scenarios"])

# -----------------------------
# TAB 1: Business Performance
# -----------------------------
with perf_tab:
    st.subheader("Business Performance & Financial Insights")
    col1, col2, col3, col4 = st.columns(4)

    rev_cagr = compute_cagr(fin["Revenue_Cr"].iloc[0], fin["Revenue_Cr"].iloc[-1], len(fin) - 1)
    prof_cagr = compute_cagr(fin["Profit_Cr"].iloc[0], fin["Profit_Cr"].iloc[-1], len(fin) - 1)
    latest_margin = (fin["Profit_Cr"].iloc[-1] / fin["Revenue_Cr"].iloc[-1]) if fin["Revenue_Cr"].iloc[-1] else np.nan

    with col1:
        kpi_card("Revenue (Latest)", format_cr(fin["Revenue_Cr"].iloc[-1]))
    with col2:
        kpi_card("Profit (Latest)", format_cr(fin["Profit_Cr"].iloc[-1]))
    with col3:
        kpi_card("Revenue CAGR", pct(rev_cagr))
    with col4:
        kpi_card("Profit Margin (Latest)", pct(latest_margin))

    # Revenue & Profit trend
    trend_df = fin.melt(id_vars=["Year"], value_vars=["Revenue_Cr", "Profit_Cr"], var_name="Metric", value_name="Value")
    line = (
        alt.Chart(trend_df)
        .mark_line(point=True)
        .encode(
            x=alt.X("Year:O", title="Financial Year"),
            y=alt.Y("Value:Q", title="₹ Cr"),
            color=alt.Color("Metric:N", legend=alt.Legend(title="Metric", orient="bottom")),
            tooltip=["Year", "Metric", alt.Tooltip("Value:Q", format=",.0f")],
        )
        .properties(height=360, title="Revenue & Profit Trend")
    )
    st.altair_chart(line, use_container_width=True)

    # Product Mix stacked bar (normalized)
    prod_chart = stacked_bar(
        fin,
        x="Year",
        y_fields=["Hair_Oil", "Foods", "Personal_Care", "Other"],
        y_titles=["Hair Oil", "Foods (Saffola)", "Personal Care (Livon)", "Other"],
        title="Product Mix Contribution (Normalized)",
    )
    st.altair_chart(prod_chart, use_container_width=True)

# -----------------------------
# TAB 2: Consumer Insights
# -----------------------------
with consumer_tab:
    st.subheader("Consumer & Market Insights")

    left, right = st.columns([1, 1])

    with left:
        st.markdown("### Sentiment by Product")
        sent_long = sentiment.melt(id_vars=["Product", "Keywords"], value_vars=["Positive", "Neutral", "Negative"], var_name="Sentiment", value_name="Proportion")
        bar = (
            alt.Chart(sent_long)
            .mark_bar()
            .encode(
                x=alt.X("Product:N", title="Product"),
                y=alt.Y("Proportion:Q", axis=alt.Axis(format="%")),
                color=alt.Color("Sentiment:N", legend=alt.Legend(orient="bottom")),
                tooltip=["Product", "Sentiment", alt.Tooltip("Proportion:Q", format=".0%")],
            )
            .properties(height=360)
        )
        st.altair_chart(bar, use_container_width=True)

    with right:
        st.markdown("### Top Review Keywords (Proxy Word Cloud)")
        # Create a flat table of keyword frequencies
        kw_rows = []
        for _, row in sentiment.iterrows():
            for k, v in (row.get("Keywords", {}) or {}).items():
                kw_rows.append({"Product": row["Product"], "Keyword": k, "Frequency": v})
        kw_df = pd.DataFrame(kw_rows)
        if not kw_df.empty:
            kw_chart = (
                alt.Chart(kw_df)
                .mark_bar()
                .encode(
                    x=alt.X("Keyword:N", sort="-y"),
                    y=alt.Y("Frequency:Q"),
                    color="Product:N",
                    tooltip=["Product", "Keyword", "Frequency"],
                )
                .properties(height=360)
            )
            st.altair_chart(kw_chart, use_container_width=True)
        else:
            st.info("Upload a keywords file to view keyword frequencies.")

    st.caption("Note: Sentiment and keywords are dummy proxies mimicking real e-commerce review patterns.")

# -----------------------------
# TAB 3: Forecasting & Scenarios
# -----------------------------
with forecast_tab:
    st.subheader("Predictive Forecasting & Margin Scenarios")

    # Forecast next 4 quarters using simple linear trend
    fc_periods = st.slider("Forecast Horizon (quarters)", 1, 8, 4)

    fc_values, resid_std = linear_forecast(qr["Revenue_Cr"], periods_ahead=fc_periods)
    future_quarters = []

    # Generate quarter labels rolling forward from the last quarter label
    def next_quarter_label(q_label):
        q, year = q_label.split()
        q_idx = int(q[1])
        year = int(year)
        q_idx += 1
        if q_idx > 4:
            q_idx = 1
            year += 1
        return f"Q{q_idx} {year}"

    last_label = qr["Quarter"].iloc[-1]
    for _ in range(fc_periods):
        last_label = next_quarter_label(last_label)
        future_quarters.append(last_label)

    hist_df = qr.copy()
    hist_df["Type"] = "Actual"

    fc_df = pd.DataFrame({"Quarter": future_quarters, "Revenue_Cr": fc_values, "Type": "Forecast"})

    combined = pd.concat([hist_df, fc_df], ignore_index=True)

    line_fc = (
        alt.Chart(combined)
        .mark_line(point=True)
        .encode(
            x=alt.X("Quarter:N", sort=list(combined["Quarter"].unique())),
            y=alt.Y("Revenue_Cr:Q", title="₹ Cr"),
            color=alt.Color("Type:N", legend=alt.Legend(orient="bottom")),
            tooltip=["Quarter", alt.Tooltip("Revenue_Cr:Q", format=",.0f"), "Type"],
        )
        .properties(height=360, title="Quarterly Revenue: Actuals & Forecast")
    )
    st.altair_chart(line_fc, use_container_width=True)

    # Confidence band (±1 std of residuals) for forecast points only
    if resid_std > 0:
        band_df = fc_df.copy()
        band_df["Lower"] = band_df["Revenue_Cr"] - resid_std
        band_df["Upper"] = band_df["Revenue_Cr"] + resid_std
        band = (
            alt.Chart(band_df)
            .mark_area(opacity=0.2)
            .encode(
                x="Quarter:N",
                y="Lower:Q",
                y2="Upper:Q",
                tooltip=["Quarter", alt.Tooltip("Lower:Q", format=",.0f"), alt.Tooltip("Upper:Q", format=",.0f")],
            )
            .properties(height=80)
        )
        st.altair_chart(band, use_container_width=True)
        st.caption("Shaded band: ±1σ around forecast (naive residual-based uncertainty).")

    st.divider()

    st.markdown("### Raw Material Cost Scenario → Margin Impact")
    st.caption("Illustrative margin model using assumptions in the sidebar.")

    colA, colB, colC, colD = st.columns(4)

    latest_rev = fin["Revenue_Cr"].iloc[-1]
    # Base COGS & RM cost
    base_cogs = latest_rev * (cogs_pct / 100)
    base_rm = base_cogs * (rm_share_of_cogs / 100)
    base_other_cogs = base_cogs - base_rm

    # Shocked RM cost
    shocked_rm = base_rm * (1 + rm_shock / 100)
    shocked_cogs = shocked_rm + base_other_cogs

    base_profit = fin["Profit_Cr"].iloc[-1]
    # Approximate operating expenses as Revenue - COGS - Profit (from latest year)
    opex_approx = max(latest_rev - base_cogs - base_profit, 0)

    # New profit after RM shock (holding price & volume constant)
    new_profit = latest_rev - shocked_cogs - opex_approx
    new_margin = new_profit / latest_rev if latest_rev else np.nan
    base_margin = base_profit / latest_rev if latest_rev else np.nan

    with colA:
        kpi_card("Latest Revenue", format_cr(latest_rev))
    with colB:
        kpi_card("Base Profit Margin", pct(base_margin))
    with colC:
        kpi_card("RM Cost Change", f"{rm_shock:+d}%")
    with colD:
        kpi_card("New Profit Margin", pct(new_margin))

    # Visualization of margin impact
    margin_df = pd.DataFrame(
        {
            "Scenario": ["Base", "After RM Shock"],
            "Profit_Margin": [base_margin, new_margin],
        }
    )

    margin_chart = (
        alt.Chart(margin_df)
        .mark_bar()
        .encode(
            x=alt.X("Scenario:N"),
            y=alt.Y("Profit_Margin:Q", axis=alt.Axis(format="%"), title="Profit Margin"),
            tooltip=["Scenario", alt.Tooltip("Profit_Margin:Q", format=".1%")],
        )
        .properties(height=300, title="Profit Margin: Base vs Scenario")
    )
    st.altair_chart(margin_chart, use_container_width=True)

    st.info(
        "This scenario assumes price & volume are constant and that only raw material costs change. "
        "In a full project, we incorporate price elasticities, demand response, hedging, and mix effects."
    )

# -----------------------------
# Footer
# -----------------------------
st.divider()
st.caption(
    "Demo app with dummy/public-like data for Marico. Built by Ketarth Data Insights — "
    "Replace with client data via sidebar uploaders for a tailored walkthrough."
)
