import os
import re
import json
import pandas as pd
import altair as alt
import streamlit as st

# ============ Page Configuration ============
st.set_page_config(
    page_title="PC Game Market & Player Insights Dashboard",
    page_icon="🎮",
    layout="wide",
)

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
CLEAN_PARQUET = os.path.join(WORK_DIR, "reviews_clean.parquet")
METRICS_JSON = os.path.join(WORK_DIR, "stage2_metrics.json")

# ============ Feedback Topic Keywords ============
TOPIC_KEYWORDS = {
    "Performance & Bugs": [
        r"\bcrash\w*", r"\blag\w*", r"\bbug\w*", r"\bfps\b", r"\bfreez\w*",
        r"\boptimiz\w*", r"\bglitch\w*", r"\bstutter\w*", r"\bframe\s*rate",
        r"\bloading\b", r"\bperformance\b",
    ],
    "Gameplay": [
        r"\bgameplay\b", r"\bcombat\b", r"\bmechanic\w*", r"\bcontrol\w*",
        r"\brepetitive\b", r"\bboring\b", r"\bclunky\b", r"\bmission\w*",
        r"\bquest\w*", r"\bfun\b",
    ],
    "Graphics": [
        r"\bgraphic\w*", r"\bvisual\w*", r"\banimat\w*", r"\btexture\w*",
        r"\bmodel\w*", r"\bart\s*style", r"\bdated\b", r"\bugly\b",
    ],
    "Story & Characters": [
        r"\bstory\b", r"\bplot\b", r"\bcharacter\w*", r"\bnarrative\b",
        r"\bwriting\b", r"\bwritten\b", r"\bending\b", r"\bdialogue\b",
        r"\bvoice\s*act\w*",
    ],
    "Pricing & Value": [
        r"\bprice\b", r"\bpricing\b", r"\bexpensive\b", r"\boverpriced\b",
        r"\bdlc\b", r"\bpay\s*to\s*win", r"\bmicrotransaction\w*", r"\bmoney\b",
        r"\brefund\b", r"\bworth\b", r"\bshort\b",
    ],
    "Multiplayer & Connectivity": [
        r"\bmultiplayer\b", r"\bserver\w*", r"\bconnection\b", r"\bdisconnect\w*",
        r"\bmatchmaking\b", r"\bco-?op\b", r"\bonline\b", r"\bping\b",
        r"\blobby\b", r"\bcheater\w*", r"\bhacker\w*",
    ],
    "Balance & Difficulty": [
        r"\bbalance\w*", r"\bunfair\b", r"\bdifficulty\b", r"\bdifficult\b",
        r"\bhard\b", r"\beasy\b", r"\bgrind\w*", r"\bai\b", r"\bnerf\w*",
        r"\boverpowered\b", r"\bfrustrat\w*",
    ],
}

TOPIC_ACTIONS = {
    "Performance & Bugs": "Prioritize crash/bug fixes, FPS stability, and pre-launch optimization.",
    "Gameplay": "Refine core loop, combat feel, controls, and reduce repetitive missions.",
    "Graphics": "Improve visual consistency, animations, textures, and UI clarity.",
    "Story & Characters": "Strengthen narrative pacing, dialogue quality, and character motivation.",
    "Pricing & Value": "Re-evaluate launch pricing, content length, and DLC value proposition.",
    "Multiplayer & Connectivity": "Stabilize servers, matchmaking, and anti-cheat before scaling player acquisition.",
    "Balance & Difficulty": "Tune progression curves, AI behavior, and grind/difficulty spikes.",
}

TOPIC_PATTERNS = {
    topic: re.compile("|".join(patterns), flags=re.IGNORECASE)
    for topic, patterns in TOPIC_KEYWORDS.items()
}


# ============ Data Loading ============
@st.cache_data
def load_data():
    df = pd.read_parquet(CLEAN_PARQUET)
    df["review_year_num"] = pd.to_numeric(df["review_year"], errors="coerce")
    df["release_year_num"] = pd.to_numeric(df["release_year"], errors="coerce")
    df["rating_norm_10"] = pd.to_numeric(df["rating_norm_10"], errors="coerce")
    df["sentiment"] = pd.to_numeric(df["sentiment"], errors="coerce")
    df["review_text_str"] = df["review_text"].fillna("").astype(str)
    return df


@st.cache_data
def load_metrics():
    if os.path.exists(METRICS_JSON):
        with open(METRICS_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_data
def compute_negative_topic_flags(texts: pd.Series) -> pd.DataFrame:
    """Match predefined feedback topic keywords on negative review texts."""
    flags = {}
    for topic, pattern in TOPIC_PATTERNS.items():
        flags[topic] = texts.str.contains(pattern, regex=True)
    return pd.DataFrame(flags, index=texts.index)


df = load_data()
metrics = load_metrics()

# ============ Header ============
st.title("🎮 PC Game Market & Player Insights Dashboard")
st.caption(
    "Helping game producers & product managers in small/medium PC studios identify promising genres, "
    "benchmark competitors, and prioritize player feedback. | Historical Dataset: 2001–2023"
)

# ============ Sidebar Filters ============
st.sidebar.header("Filters")

all_genres = df["primary_genre"].value_counts().head(15).index.tolist()
valid_years = df["review_year_num"].dropna()
min_y = int(valid_years.min()) if not valid_years.empty else 2001
max_y = int(valid_years.max()) if not valid_years.empty else 2023
default_start_y = max(min_y, 2005)

if st.sidebar.button("Reset Filters", use_container_width=True):
    st.session_state["sel_genres"] = all_genres[:10]
    st.session_state["sel_games"] = []
    st.session_state["sel_years"] = (default_start_y, max_y)
    st.session_state["min_reviews"] = 20
    st.rerun()

sel_genres = st.sidebar.multiselect(
    "Primary Genre (Top 15)",
    options=all_genres,
    default=st.session_state.get("sel_genres", all_genres[:10]),
    key="sel_genres",
)

# Game Title options dynamically follow selected genres
genre_scope = df[df["primary_genre"].isin(sel_genres)] if sel_genres else df
game_options = (
    genre_scope["game_title"].dropna().value_counts().head(300).index.tolist()
    if "game_title" in genre_scope.columns
    else []
)
sel_games = st.sidebar.multiselect(
    "Game Title (Optional Filter)",
    options=game_options,
    default=[g for g in st.session_state.get("sel_games", []) if g in game_options],
    key="sel_games",
    help="Filter the dashboard to specific titles (showing top 300 by review count in selected genres).",
)

sel_years = st.sidebar.slider(
    "Review Year Range",
    min_value=min_y,
    max_value=max_y,
    value=st.session_state.get("sel_years", (default_start_y, max_y)),
    key="sel_years",
)

min_reviews = st.sidebar.slider(
    "Min Player Reviews per Game (Benchmarking & Matrix)",
    min_value=1,
    max_value=200,
    value=st.session_state.get("min_reviews", 20),
    key="min_reviews",
)

st.sidebar.divider()
st.sidebar.markdown(
    "**Target Users:**\n"
    "- Game Producers & PMs (SME PC Studios)\n\n"
    "**3 Core Decisions:**\n"
    "1. What genre should we develop?\n"
    "2. Who should we benchmark against?\n"
    "3. What should we improve first?"
)

# ============ Apply Global Filters ============
filtered = df.copy()
if sel_genres:
    filtered = filtered[filtered["primary_genre"].isin(sel_genres)]
if sel_games:
    filtered = filtered[filtered["game_title"].isin(sel_games)]
filtered = filtered[
    filtered["review_year_num"].between(sel_years[0], sel_years[1])
    | filtered["review_year_num"].isna()
]

user_df = filtered[filtered["reviewer_type"] == "User"].copy()
critic_df = filtered[filtered["reviewer_type"] == "Critic"].copy()

# ============ Navigation Tabs ============
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Genre Opportunities",
    "2. Competitors",
    "3. Player Feedback",
    "4. Model & Data Quality",
])

# =========================================================
# TAB 1: GENRE OPPORTUNITIES (What should we develop?)
# =========================================================
with tab1:
    st.subheader("Genre Opportunities — What Should We Develop?")
    st.caption(
        "Compare genres by player attention (average reviews per game), player satisfaction, "
        "and critic-player rating gaps. Data reflects historical reviews (not live sales)."
    )

    total_games = filtered["game_title"].nunique() if "game_title" in filtered.columns else 0
    player_reviews_cnt = len(user_df)
    avg_player_rating = user_df["rating_norm_10"].mean()
    avg_critic_rating = critic_df["rating_norm_10"].mean()
    player_pos_rate = user_df["sentiment"].mean() * 100 if len(user_df) > 0 else float("nan")
    critic_player_gap = (
        avg_critic_rating - avg_player_rating
        if pd.notna(avg_critic_rating) and pd.notna(avg_player_rating)
        else float("nan")
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Games", f"{total_games:,}")
    k2.metric("Player Reviews", f"{player_reviews_cnt:,}")
    k3.metric("Avg Player Rating", f"{avg_player_rating:.2f}" if pd.notna(avg_player_rating) else "N/A")
    k4.metric("Positive Review Rate", f"{player_pos_rate:.1f}%" if pd.notna(player_pos_rate) else "N/A")
    k5.metric(
        "Critic–Player Gap",
        f"{critic_player_gap:+.2f}" if pd.notna(critic_player_gap) else "N/A",
        help="Average Critic Rating minus Average Player Rating. Positive means critics rate higher than players.",
    )

    st.divider()

    # Build Genre Opportunity Matrix using Player Reviews
    if not user_df.empty:
        g_user = (
            user_df.groupby("primary_genre")
            .agg(
                games=("game_title", "nunique"),
                player_reviews=("sentiment", "count"),
                avg_player_rating=("rating_norm_10", "mean"),
                positive_rate=("sentiment", "mean"),
            )
            .reset_index()
        )
        g_user["reviews_per_game"] = g_user["player_reviews"] / g_user["games"].clip(lower=1)
        g_user["positive_rate"] = g_user["positive_rate"] * 100

        g_critic = (
            critic_df.groupby("primary_genre")
            .agg(avg_critic_rating=("rating_norm_10", "mean"))
            .reset_index()
        )
        genre_matrix = g_user.merge(g_critic, on="primary_genre", how="left")
        genre_matrix["rating_gap"] = (
            genre_matrix["avg_critic_rating"] - genre_matrix["avg_player_rating"]
        )
        genre_matrix_plot = genre_matrix[genre_matrix["player_reviews"] >= max(10, min_reviews)].copy()

        st.subheader("Genre Opportunity Matrix (Reviews per Game vs. Player Positive Rate)")
        st.caption(
            "Using average player reviews per game avoids bias toward broad umbrella genres with many titles. "
            "Bubble size represents the number of unique games."
        )

        if len(genre_matrix_plot) >= 2:
            x_med = float(genre_matrix_plot["reviews_per_game"].median())
            y_med = float(genre_matrix_plot["positive_rate"].median())

            def classify_quadrant(row):
                if row["reviews_per_game"] >= x_med and row["positive_rate"] >= y_med:
                    return "Strong Performers (High Attn / High Sat)"
                elif row["reviews_per_game"] < x_med and row["positive_rate"] >= y_med:
                    return "Niche Candidates (Low Attn / High Sat)"
                elif row["reviews_per_game"] >= x_med and row["positive_rate"] < y_med:
                    return "Improvement Opportunities (High Attn / Lower Sat)"
                else:
                    return "Low Priority (Low Attn / Lower Sat)"

            genre_matrix_plot["Quadrant"] = genre_matrix_plot.apply(classify_quadrant, axis=1)

            base = alt.Chart(genre_matrix_plot).encode(
                x=alt.X(
                    "reviews_per_game:Q",
                    title="Average Player Reviews per Game (Attention)",
                ),
                y=alt.Y(
                    "positive_rate:Q",
                    title="Positive Player Review Rate (%)",
                    scale=alt.Scale(zero=False),
                ),
            )

            bubbles = base.mark_circle(opacity=0.82, stroke="black", strokeWidth=0.6).encode(
                size=alt.Size(
                    "games:Q",
                    title="Unique Games",
                    scale=alt.Scale(range=[80, 900]),
                ),
                color=alt.Color(
                    "Quadrant:N",
                    title="Strategic Quadrant",
                    scale=alt.Scale(
                        domain=[
                            "Strong Performers (High Attn / High Sat)",
                            "Niche Candidates (Low Attn / High Sat)",
                            "Improvement Opportunities (High Attn / Lower Sat)",
                            "Low Priority (Low Attn / Lower Sat)",
                        ],
                        range=["#2ca02c", "#1f77b4", "#ff7f0e", "#9aa0a6"],
                    ),
                ),
                tooltip=[
                    alt.Tooltip("primary_genre:N", title="Genre"),
                    alt.Tooltip("games:Q", title="Unique Games", format=","),
                    alt.Tooltip("player_reviews:Q", title="Player Reviews", format=","),
                    alt.Tooltip("reviews_per_game:Q", title="Avg Reviews/Game", format=".1f"),
                    alt.Tooltip("positive_rate:Q", title="Positive Rate (%)", format=".1f"),
                    alt.Tooltip("avg_player_rating:Q", title="Avg Player Rating", format=".2f"),
                    alt.Tooltip("rating_gap:Q", title="Critic–Player Gap", format="+.2f"),
                ],
            )

            labels = base.mark_text(dy=-14, fontSize=11, fontWeight="bold").encode(
                text="primary_genre:N"
            )

            v_rule = alt.Chart(pd.DataFrame({"x": [x_med]})).mark_rule(
                strokeDash=[5, 4], color="#666666"
            ).encode(x="x:Q")
            h_rule = alt.Chart(pd.DataFrame({"y": [y_med]})).mark_rule(
                strokeDash=[5, 4], color="#666666"
            ).encode(y="y:Q")

            st.altair_chart(
                (v_rule + h_rule + bubbles + labels).properties(height=420).interactive(),
                use_container_width=True,
            )
        else:
            st.info("Select at least 2 genres (or lower Min Reviews) to display the quadrant matrix.")

        # Row: Genre Comparison & Rating Gap
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            st.subheader("Average Rating by Genre (User vs. Critic)")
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
                st.info("No data available.")

        with col_g2:
            st.subheader("Genres by Player Review Volume")
            genre_counts = user_df["primary_genre"].value_counts().head(10)
            if not genre_counts.empty:
                st.bar_chart(genre_counts)
            else:
                st.info("No player review data available.")

        # Row: Annual Trend & Rating Distribution
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.subheader("Annual Average Rating Trend")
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
                st.info("No valid year data available.")

        with col_t2:
            st.subheader("Player Rating Distribution (0–10 Scale)")
            rating_bins = (
                user_df["rating_norm_10"]
                .dropna()
                .round()
                .astype(int)
                .value_counts()
                .reindex(range(0, 11), fill_value=0)
            )
            st.bar_chart(rating_bins)

        # Dynamic Business Insights
        st.divider()
        st.subheader("Key Findings & Recommended Actions (Dynamic)")
        if not genre_matrix.empty:
            bench_pos = float(genre_matrix["positive_rate"].mean())
            best_row = genre_matrix.sort_values("positive_rate", ascending=False).iloc[0]
            best_diff = best_row["positive_rate"] - bench_pos
            worst_gap_df = genre_matrix.dropna(subset=["rating_gap"]).sort_values(
                "rating_gap", ascending=False
            )

            c_i1, c_i2 = st.columns(2)
            with c_i1:
                st.success(
                    f"**Genre to Explore — {best_row['primary_genre']}**\n\n"
                    f"Achieved **{best_row['positive_rate']:.1f}%** positive player review rate "
                    f"(**{best_diff:+.1f} pp** vs. selected benchmark of {bench_pos:.1f}%) across "
                    f"**{int(best_row['games']):,}** games and **{int(best_row['player_reviews']):,}** player reviews. "
                    f"Producers should inspect top titles in this genre in the *Competitors* tab before greenlighting."
                )

            with c_i2:
                if not worst_gap_df.empty:
                    gap_row = worst_gap_df.iloc[0]
                    if gap_row["rating_gap"] > 0.3:
                        st.warning(
                            f"**Expectation Risk — {gap_row['primary_genre']}**\n\n"
                            f"Critics rate this genre **{gap_row['rating_gap']:+.2f}** points higher than players "
                            f"({gap_row['avg_critic_rating']:.2f} vs. {gap_row['avg_player_rating']:.2f}). "
                            f"Avoid over-relying on press hype; check recurring player complaints in the *Player Feedback* tab."
                        )
                    else:
                        st.info(
                            f"**Aligned Reception — {gap_row['primary_genre']}**\n\n"
                            f"Critic and player ratings are relatively close (gap: **{gap_row['rating_gap']:+.2f}**). "
                            f"Use player reviews directly to identify differentiation opportunities."
                        )
                else:
                    st.info("No critic ratings available in the current filter selection to compute a rating gap.")
    else:
        st.info("No player review data available for the current filters.")


# =========================================================
# TAB 2: COMPETITOR BENCHMARKING (Who should we benchmark?)
# =========================================================
with tab2:
    st.subheader("Competitor Benchmarking — Who Should We Benchmark Against?")
    st.caption(
        "Select 2–5 specific games to compare player ratings, critic scores, positive rates, "
        "and gaps relative to their genre average."
    )

    if not user_df.empty and "game_title" in filtered.columns:
        u_game = (
            user_df.groupby(["game_title", "primary_genre"])
            .agg(
                player_reviews=("sentiment", "count"),
                player_rating=("rating_norm_10", "mean"),
                positive_rate=("sentiment", "mean"),
            )
            .reset_index()
        )
        u_game["positive_rate"] = u_game["positive_rate"] * 100

        c_game = (
            critic_df.groupby(["game_title", "primary_genre"])
            .agg(
                critic_reviews=("rating_norm_10", "count"),
                critic_rating=("rating_norm_10", "mean"),
            )
            .reset_index()
        )

        game_stats = u_game.merge(c_game, on=["game_title", "primary_genre"], how="left")
        game_stats["rating_gap"] = game_stats["critic_rating"] - game_stats["player_rating"]
        eligible_games = game_stats[game_stats["player_reviews"] >= min_reviews].copy()

        if eligible_games.empty:
            st.warning(
                f"No games have at least {min_reviews} player reviews in the current filters. "
                f"Lower 'Min Player Reviews per Game' in the sidebar."
            )
        else:
            default_picks = eligible_games.sort_values("player_reviews", ascending=False)[
                "game_title"
            ].head(3).tolist()
            comp_games = st.multiselect(
                "Select 2–5 Games to Compare",
                options=sorted(eligible_games["game_title"].unique().tolist()),
                default=default_picks,
                max_selections=5,
            )

            if comp_games:
                comp_df = eligible_games[eligible_games["game_title"].isin(comp_games)].copy()
                display_comp = comp_df[[
                    "game_title", "primary_genre", "player_rating", "critic_rating",
                    "positive_rate", "player_reviews", "rating_gap",
                ]].rename(columns={
                    "game_title": "Game",
                    "primary_genre": "Genre",
                    "player_rating": "Player Rating",
                    "critic_rating": "Critic Rating",
                    "positive_rate": "Positive Rate (%)",
                    "player_reviews": "Player Reviews",
                    "rating_gap": "Rating Gap (Critic−Player)",
                })
                st.dataframe(
                    display_comp.round(2),
                    use_container_width=True,
                    hide_index=True,
                )

                # Comparison vs Genre Average for a single selected title
                st.markdown("#### Selected Game vs. Genre Average")
                focus_game = st.selectbox("Choose a game to benchmark against its genre:", comp_games)
                f_row = comp_df[comp_df["game_title"] == focus_game].iloc[0]
                f_genre = f_row["primary_genre"]
                genre_peers = user_df[user_df["primary_genre"] == f_genre]
                g_avg_rating = genre_peers["rating_norm_10"].mean()
                g_avg_pos = genre_peers["sentiment"].mean() * 100

                bench_table = pd.DataFrame([
                    {
                        "Metric": "Player Rating (0–10)",
                        "Selected Game": round(float(f_row["player_rating"]), 2),
                        f"{f_genre} Average": round(float(g_avg_rating), 2),
                        "Difference": f"{f_row['player_rating'] - g_avg_rating:+.2f}",
                    },
                    {
                        "Metric": "Positive Review Rate (%)",
                        "Selected Game": round(float(f_row["positive_rate"]), 1),
                        f"{f_genre} Average": round(float(g_avg_pos), 1),
                        "Difference": f"{f_row['positive_rate'] - g_avg_pos:+.1f} pp",
                    },
                ])
                st.dataframe(bench_table, use_container_width=True, hide_index=True)

            st.divider()
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                st.subheader("Top 10 Games by Player Satisfaction")
                top_sat = (
                    eligible_games.sort_values(
                        ["positive_rate", "player_rating", "player_reviews"],
                        ascending=[False, False, False],
                    )
                    .head(10)[["game_title", "primary_genre", "player_rating", "positive_rate", "player_reviews"]]
                    .rename(columns={
                        "game_title": "Game",
                        "primary_genre": "Genre",
                        "player_rating": "Player Rating",
                        "positive_rate": "Positive %",
                        "player_reviews": "Reviews",
                    })
                )
                st.dataframe(top_sat.round(2), use_container_width=True, hide_index=True)

            with col_b2:
                st.subheader("Top 10 Games by Player Review Volume")
                top_vol = (
                    eligible_games.sort_values("player_reviews", ascending=False)
                    .head(10)[["game_title", "primary_genre", "player_rating", "positive_rate", "player_reviews"]]
                    .rename(columns={
                        "game_title": "Game",
                        "primary_genre": "Genre",
                        "player_rating": "Player Rating",
                        "positive_rate": "Positive %",
                        "player_reviews": "Reviews",
                    })
                )
                st.dataframe(top_vol.round(2), use_container_width=True, hide_index=True)
    else:
        st.info("No player review data available for competitor benchmarking.")


# =========================================================
# TAB 3: PLAYER FEEDBACK ANALYSIS (What should we improve?)
# =========================================================
with tab3:
    st.subheader("Player Feedback Analysis — What Should We Improve First?")
    st.caption(
        "Keyword-based topic tagging on negative player reviews (`sentiment == 0`). "
        "Note: one review can mention multiple topics, and keyword presence indicates topic mention rather than proven causation."
    )

    neg_reviews = user_df[user_df["sentiment"] == 0].copy()
    if neg_reviews.empty:
        st.info("No negative player reviews match the current filter selection.")
    else:
        topic_flags = compute_negative_topic_flags(neg_reviews["review_text_str"])
        total_neg = len(neg_reviews)

        topic_summary = []
        for topic in TOPIC_KEYWORDS.keys():
            count = int(topic_flags[topic].sum())
            pct = (count / total_neg * 100) if total_neg > 0 else 0
            topic_summary.append({
                "Feedback Topic": topic,
                "Negative Mentions": count,
                "Share of Negative Reviews (%)": round(pct, 1),
                "Suggested Action": TOPIC_ACTIONS[topic],
            })
        topic_df = pd.DataFrame(topic_summary).sort_values("Negative Mentions", ascending=False)

        top_topic = topic_df.iloc[0]
        st.error(
            f"**Top Development Priority — {top_topic['Feedback Topic']}**\n\n"
            f"Mentioned in **{top_topic['Share of Negative Reviews (%)']:.1f}%** "
            f"({int(top_topic['Negative Mentions']):,} of {total_neg:,}) negative player reviews "
            f"under the current filters. **Recommended Action:** {top_topic['Suggested Action']}"
        )

        f_col1, f_col2 = st.columns([1.2, 1.8])
        with f_col1:
            st.markdown("#### Mentioned Topics in Negative Reviews")
            chart_df = topic_df.set_index("Feedback Topic")["Share of Negative Reviews (%)"]
            st.bar_chart(chart_df)

        with f_col2:
            st.markdown("#### Development Priorities (Dynamic)")
            st.dataframe(topic_df, use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("#### Explore Real Negative Player Reviews by Topic")
        sel_topic = st.selectbox(
            "Select a feedback topic to inspect matching reviews:",
            options=topic_df["Feedback Topic"].tolist(),
        )
        matched_idx = topic_flags.index[topic_flags[sel_topic]]
        matched_reviews = neg_reviews.loc[matched_idx]

        if matched_reviews.empty:
            st.info(f"No negative reviews matched keywords for **{sel_topic}**.")
        else:
            st.caption(f"Showing up to 10 of {len(matched_reviews):,} matching negative reviews.")
            show_cols = [
                c for c in ["game_title", "primary_genre", "rating_norm_10", "review_year", "review_text"]
                if c in matched_reviews.columns
            ]
            st.dataframe(
                matched_reviews[show_cols].head(10),
                use_container_width=True,
                hide_index=True,
            )


# =========================================================
# TAB 4: MODEL & DATA QUALITY (Technical Rigor)
# =========================================================
with tab4:
    st.subheader("Model & Data Quality — Pipeline Verification")
    st.caption(
        "Technical overview retained for evaluation and reproducibility. "
        "Pipeline: MongoDB Atlas → PySpark ETL & MLlib → Streamlit Dashboard."
    )

    models_info = metrics.get("models", {})
    if models_info:
        ml_df = pd.DataFrame(models_info).T.reset_index().rename(columns={"index": "Model"})
        m_col1, m_col2 = st.columns([1.2, 1.8])
        with m_col1:
            st.markdown("#### PySpark MLlib Evaluation")
            st.dataframe(ml_df, use_container_width=True, hide_index=True)
            raw_cnt = metrics.get("raw_count", 0)
            clean_cnt = metrics.get("clean_count", 0)
            st.caption(f"Dataset Size: {raw_cnt:,} raw records → {clean_cnt:,} cleaned records")
        with m_col2:
            if {"accuracy", "f1"}.issubset(ml_df.columns):
                st.markdown("#### Model Comparison (Accuracy vs. F1)")
                st.bar_chart(ml_df.set_index("Model")[["accuracy", "f1"]], stack=False)
    else:
        st.warning("stage2_metrics.json not found. Run Stage 2 to populate evaluation metrics.")

    st.info(
        "**Methodological Notes (Transparency for Evaluators):**\n"
        "- **Actual vs. Predicted Sentiment:** The `sentiment` column displayed in Tabs 1–3 is the **ground-truth label** "
        "derived from the cleaned dataset (not live model inference inside Streamlit). The PySpark MLlib metrics above "
        "evaluate offline model performance from Stage 2.\n"
        "- **Majority-Class Baseline Check:** Because positive reviews make up ~74.5% of the full dataset, compare "
        "Logistic Regression accuracy (~78.4%) alongside class-level recall and confusion matrix in the Stage 2 notebook.\n"
        "- **Historical Scope:** Reviews span 2001–2023; insights support historical benchmarking and design prioritization "
        "rather than real-time monitoring or revenue forecasting."
    )

    with st.expander("Preview Cleaned Dataset Sample (First 100 Rows)"):
        show_cols = [
            "game_title", "primary_genre", "reviewer_type",
            "rating_norm_10", "sentiment", "review_year", "review_len", "review_text",
        ]
        existing_cols = [c for c in show_cols if c in filtered.columns]
        st.dataframe(filtered[existing_cols].head(100), use_container_width=True, hide_index=True)
