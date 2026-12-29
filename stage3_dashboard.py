import os
import json
import pandas as pd
import streamlit as st

# ============ Page Configuration ============
st.set_page_config(
    page_title="CCS4406 PC Game Reviews BI Dashboard",
    page_icon="🎮",
    layout="wide",
)

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
CLEAN_PARQUET = os.path.join(WORK_DIR, "reviews_clean.parquet")
METRICS_JSON = os.path.join(WORK_DIR, "stage2_metrics.json")


@st.cache_data
def load_data():
    df = pd.read_parquet(CLEAN_PARQUET)
    df["review_year_num"] = pd.to_numeric(df["review_year"], errors="coerce")
    df["release_year_num"] = pd.to_numeric(df["release_year"], errors="coerce")
    return df


@st.cache_data
def load_metrics():
    if os.path.exists(METRICS_JSON):
        with open(METRICS_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


df = load_data()
metrics = load_metrics()

# ============ Header ============
st.title("🎮 PC Game Reviews Big Data Analytics Dashboard")
st.caption("CCS4406 Group Project | Pipeline: MongoDB Atlas → PySpark ETL & MLlib → Streamlit")

# ============ Sidebar Filters ============
st.sidebar.header("Filters")

reviewer_types = sorted(df["reviewer_type"].dropna().unique().tolist())
sel_types = st.sidebar.multiselect("Reviewer Type", reviewer_types, default=reviewer_types)

top_genres = df["primary_genre"].value_counts().head(15).index.tolist()
sel_genres = st.sidebar.multiselect("Primary Genre (Top 15)", top_genres, default=top_genres[:8])

valid_years = df["review_year_num"].dropna()
if not valid_years.empty:
    min_y, max_y = int(valid_years.min()), int(valid_years.max())
    sel_years = st.sidebar.slider("Review Year Range", min_y, max_y, (max(min_y, 2005), max_y))
else:
    sel_years = None

# Apply Filters
filtered = df[df["reviewer_type"].isin(sel_types)]
if sel_genres:
    filtered = filtered[filtered["primary_genre"].isin(sel_genres)]
if sel_years:
    filtered = filtered[
        filtered["review_year_num"].between(sel_years[0], sel_years[1])
        | filtered["review_year_num"].isna()
    ]

# ============ KPI Cards ============
st.subheader("Key Metrics Overview")
c1, c2, c3, c4, c5 = st.columns(5)

user_avg = filtered.loc[filtered["reviewer_type"] == "User", "rating_norm_10"].mean()
critic_avg = filtered.loc[filtered["reviewer_type"] == "Critic", "rating_norm_10"].mean()
pos_rate = filtered["sentiment"].mean() * 100 if len(filtered) > 0 else 0

models_info = metrics.get("models", {})
best_acc = max((v.get("accuracy", 0) for v in models_info.values()), default=0)

c1.metric("Filtered Reviews", f"{len(filtered):,}")
c2.metric("Avg User Rating (0–10)", f"{user_avg:.2f}" if pd.notna(user_avg) else "N/A")
c3.metric("Avg Critic Rating (0–10)", f"{critic_avg:.2f}" if pd.notna(critic_avg) else "N/A")
c4.metric("Positive Sentiment Rate", f"{pos_rate:.1f}%")
c5.metric("Best Model Accuracy", f"{best_acc:.4f}")

st.divider()

# ============ Charts Row 1: Genre Analysis ============
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Average Rating by Genre (User vs Critic)")
    genre_pivot = (
        filtered.pivot_table(
            index="primary_genre",
            columns="reviewer_type",
            values="rating_norm_10",
            aggfunc="mean",
        )
        .round(2)
        .sort_index()
    )
    if not genre_pivot.empty:
        st.bar_chart(genre_pivot, stack=False)
    else:
        st.info("No data available for the selected filters.")

with col_right:
    st.subheader("Top 10 Genres by Review Volume")
    genre_counts = filtered["primary_genre"].value_counts().head(10)
    if not genre_counts.empty:
        st.bar_chart(genre_counts)
    else:
        st.info("No data available for the selected filters.")

# ============ Charts Row 2: Trends & Distribution ============
col_l2, col_r2 = st.columns(2)

with col_l2:
    st.subheader("Annual Average Rating Trend (Review Year)")
    year_trend = (
        filtered.dropna(subset=["review_year_num"])
        .pivot_table(
            index="review_year_num",
            columns="reviewer_type",
            values="rating_norm_10",
            aggfunc="mean",
        )
        .round(2)
        .sort_index()
    )
    if not year_trend.empty:
        st.line_chart(year_trend)
    else:
        st.info("No valid year data available for the selected filters.")

with col_r2:
    st.subheader("Normalized Rating Distribution (0–10 Scale)")
    rating_bins = filtered["rating_norm_10"].dropna().round().value_counts().sort_index()
    if not rating_bins.empty:
        st.bar_chart(rating_bins)
    else:
        st.info("No rating data available for the selected filters.")

st.divider()

# ============ ML Model Evaluation ============
st.subheader("PySpark MLlib Sentiment Prediction Evaluation")
if models_info:
    ml_df = pd.DataFrame(models_info).T.reset_index().rename(columns={"index": "Model"})
    m_col1, m_col2 = st.columns([1, 2])
    with m_col1:
        st.dataframe(ml_df, width="stretch", hide_index=True)
        st.caption(
            f"Dataset Size: {metrics.get('raw_count', 0):,} raw records → "
            f"{metrics.get('clean_count', 0):,} cleaned records"
        )
    with m_col2:
        st.bar_chart(ml_df.set_index("Model")[["accuracy", "f1"]], stack=False)
else:
    st.warning("stage2_metrics.json not found. Please run the Stage 2 script first.")

# ============ Business Insights ============
st.subheader("Business Insights & Strategic Recommendations")
st.markdown(
    """
- **Expectation Management:** Compare user versus critic ratings across genres using the sidebar filters. For genres where critic scores consistently exceed user scores, publishers should avoid over-promising during marketing campaigns and prioritize launch-day stability.
- **Automated Sentiment Monitoring:** The PySpark MLlib TF-IDF + Logistic Regression classifier (Accuracy ~0.78) can flag surges in negative player reviews after major patches or launches, enabling operations teams to respond quickly to emerging issues.
- **Budget & Portfolio Allocation:** Combine review volume (market interest) with positive sentiment rate (reception) to allocate marketing spend toward high-volume, high-sentiment core genres while identifying promising niche categories for growth.
"""
)

# ============ Data Preview ============
with st.expander("Preview Cleaned Dataset Sample (First 100 Rows)"):
    show_cols = [
        "game_title", "primary_genre", "reviewer_type",
        "rating_norm_10", "sentiment", "review_year", "review_len", "review_text"
    ]
    existing_cols = [c for c in show_cols if c in filtered.columns]
    st.dataframe(filtered[existing_cols].head(100), width="stretch", hide_index=True)