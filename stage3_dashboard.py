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

LOW_PLAYER_SAMPLE_THRESHOLD = 50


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

reviewer_types = sorted(df["reviewer_type"].dropna().unique().tolist())
all_genres = df["primary_genre"].value_counts().head(15).index.tolist()
valid_years = df["review_year_num"].dropna()
min_y = int(valid_years.min()) if not valid_years.empty else 2001
max_y = int(valid_years.max()) if not valid_years.empty else 2023
default_start_y = max(min_y, 2005)

if st.sidebar.button("Reset Filters", use_container_width=True):
    st.session_state["sel_types"] = reviewer_types
    st.session_state["sel_genres"] = all_genres[:10]
    st.session_state["sel_games"] = []
    st.session_state["sel_years"] = (default_start_y, max_y)
    st.session_state["min_reviews"] = 20
    st.rerun()

sel_types = st.sidebar.multiselect(
    "Reviewer Type",
    options=reviewer_types,
    default=st.session_state.get("sel_types", reviewer_types),
    key="sel_types",
    help="Applies to Genre Opportunities and Competitor Benchmarking. Player Feedback has its own selector defaulting to Players.",
)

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
    "Min Reviews per Game (Benchmarking & Matrix)",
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
# 1) Full global filter (Genre + Game Title + Year + Reviewer Type)
filtered = df.copy()
if sel_types:
    filtered = filtered[filtered["reviewer_type"].isin(sel_types)]
if sel_genres:
    filtered = filtered[filtered["primary_genre"].isin(sel_genres)]
if sel_games:
    filtered = filtered[filtered["game_title"].isin(sel_games)]
filtered = filtered[
    filtered["review_year_num"].between(sel_years[0], sel_years[1])
    | filtered["review_year_num"].isna()
]

# 2) Scope ignoring Game Title filter (for accurate Genre Average benchmarking)
scope_no_game = df.copy()
if sel_types:
    scope_no_game = scope_no_game[scope_no_game["reviewer_type"].isin(sel_types)]
if sel_genres:
    scope_no_game = scope_no_game[scope_no_game["primary_genre"].isin(sel_genres)]
scope_no_game = scope_no_game[
    scope_no_game["review_year_num"].between(sel_years[0], sel_years[1])
    | scope_no_game["review_year_num"].isna()
]

# 3) Scope keeping Genre + Game Title + Year, ignoring Reviewer Type (for separate Player vs Critic views)
scope_all_types = df.copy()
if sel_genres:
    scope_all_types = scope_all_types[scope_all_types["primary_genre"].isin(sel_genres)]
if sel_games:
    scope_all_types = scope_all_types[scope_all_types["game_title"].isin(sel_games)]
scope_all_types = scope_all_types[
    scope_all_types["review_year_num"].between(sel_years[0], sel_years[1])
    | scope_all_types["review_year_num"].isna()
]

user_df = scope_all_types[scope_all_types["reviewer_type"] == "User"].copy()
critic_df = scope_all_types[scope_all_types["reviewer_type"] == "Critic"].copy()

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
        "Compare genres by review attention (average reviews per game), positive sentiment rate, "
        "and critic-player rating gaps. Data reflects historical reviews (2001–2023, not live sales)."
    )

    total_games = filtered["game_title"].nunique() if "game_title" in filtered.columns else 0
    total_reviews_cnt = len(filtered)
    user_reviews_cnt = len(user_df)
    critic_reviews_cnt = len(critic_df)

    avg_player_rating = user_df["rating_norm_10"].mean()
    avg_critic_rating = critic_df["rating_norm_10"].mean()
    player_pos_rate = user_df["sentiment"].mean() * 100 if user_reviews_cnt > 0 else float("nan")
    critic_pos_rate = critic_df["sentiment"].mean() * 100 if critic_reviews_cnt > 0 else float("nan")
    critic_player_gap = (
        avg_critic_rating - avg_player_rating
        if pd.notna(avg_critic_rating) and pd.notna(avg_player_rating)
        else float("nan")
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Games", f"{total_games:,}")
    k2.metric(
        "Total Reviews",
        f"{total_reviews_cnt:,}",
        f"User: {user_reviews_cnt:,} | Critic: {critic_reviews_cnt:,}",
        delta_color="off",
    )
    k3.metric(
        "Avg Player Rating",
        f"{avg_player_rating:.2f}" if pd.notna(avg_player_rating) else "N/A",
        f"Critic: {avg_critic_rating:.2f}" if pd.notna(avg_critic_rating) else "Critic: N/A",
        delta_color="off",
    )
    k4.metric(
        "Player Positive Rate",
        f"{player_pos_rate:.1f}%" if pd.notna(player_pos_rate) else "N/A",
        f"Critic: {critic_pos_rate:.1f}%" if pd.notna(critic_pos_rate) else "Critic: N/A",
        delta_color="off",
    )
    k5.metric(
        "Critic–Player Gap",
        f"{critic_player_gap:+.2f}" if pd.notna(critic_player_gap) else "N/A",
        help="Average Critic Rating minus Average Player Rating. Positive means critics rate higher than players.",
    )

    st.divider()

    # Build Genre Opportunity Matrix using currently selected reviews (filtered)
    if not filtered.empty:
        g_all = (
            filtered.groupby("primary_genre")
            .agg(
                games=("game_title", "nunique"),
                reviews=("sentiment", "count"),
                avg_rating=("rating_norm_10", "mean"),
                positive_rate=("sentiment", "mean"),
            )
            .reset_index()
        )
        g_all["reviews_per_game"] = g_all["reviews"] / g_all["games"].clip(lower=1)
        g_all["positive_rate"] = g_all["positive_rate"] * 100

        g_user_stats = (
            user_df.groupby("primary_genre")
            .agg(
                player_reviews=("sentiment", "count"),
                avg_player_rating=("rating_norm_10", "mean"),
            )
            .reset_index()
        )
        g_critic_stats = (
            critic_df.groupby("primary_genre")
            .agg(
                critic_reviews=("sentiment", "count"),
                avg_critic_rating=("rating_norm_10", "mean"),
            )
            .reset_index()
        )
        genre_matrix = (
            g_all.merge(g_user_stats, on="primary_genre", how="left")
            .merge(g_critic_stats, on="primary_genre", how="left")
        )
        genre_matrix["player_reviews"] = genre_matrix["player_reviews"].fillna(0).astype(int)
        genre_matrix["critic_reviews"] = genre_matrix["critic_reviews"].fillna(0).astype(int)
        genre_matrix["rating_gap"] = (
            genre_matrix["avg_critic_rating"] - genre_matrix["avg_player_rating"]
        )
        genre_matrix_plot = genre_matrix[genre_matrix["reviews"] >= max(10, min_reviews)].copy()

        st.subheader("Genre Opportunity Matrix (Reviews per Game vs. Positive Rate)")
        st.caption(
            "Using average reviews per game avoids bias toward broad umbrella genres with many titles. "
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
            genre_matrix_plot["Sample Note"] = genre_matrix_plot["player_reviews"].apply(
                lambda n: "Limited player feedback. Interpret with caution."
                if n < LOW_PLAYER_SAMPLE_THRESHOLD
                else "Sufficient player sample"
            )

            base = alt.Chart(genre_matrix_plot).encode(
                x=alt.X(
                    "reviews_per_game:Q",
                    title="Average Reviews per Game (Attention)",
                ),
                y=alt.Y(
                    "positive_rate:Q",
                    title="Positive Review Rate (%)",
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
                    alt.Tooltip("games:Q", title="Number of Games", format=","),
                    alt.Tooltip("player_reviews:Q", title="Player Review Count", format=","),
                    alt.Tooltip("critic_reviews:Q", title="Critic Review Count", format=","),
                    alt.Tooltip("reviews_per_game:Q", title="Avg Reviews/Game", format=".1f"),
                    alt.Tooltip("positive_rate:Q", title="Positive Rate (%)", format=".1f"),
                    alt.Tooltip("rating_gap:Q", title="Critic–Player Gap", format="+.2f"),
                    alt.Tooltip("Sample Note:N", title="Sample Note"),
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

            low_sample_genres = genre_matrix_plot[
                genre_matrix_plot["player_reviews"] < LOW_PLAYER_SAMPLE_THRESHOLD
            ]["primary_genre"].tolist()
            if low_sample_genres:
                st.warning(
                    f"**Limited player feedback. Interpret with caution.** "
                    f"The following genre(s) have fewer than {LOW_PLAYER_SAMPLE_THRESHOLD} player reviews "
                    f"in the current filter: {', '.join(low_sample_genres)}."
                )
        else:
            st.info("Select at least 2 genres (or lower Min Reviews) to display the quadrant matrix.")

        # Row: Genre Comparison & Volume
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
            st.subheader("Genres by Review Volume")
            genre_counts = filtered["primary_genre"].value_counts().head(10)
            if not genre_counts.empty:
                st.bar_chart(genre_counts)
            else:
                st.info("No review data available.")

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
            st.subheader("Normalized Rating Distribution (0–10 Scale)")
            rating_bins = (
                filtered["rating_norm_10"]
                .dropna()
                .round()
                .astype(int)
                .value_counts()
                .reindex(range(0, 11), fill_value=0)
            )
            st.bar_chart(rating_bins)

        # Business Insights
        st.divider()
        st.subheader("Key Findings & Recommended Actions")
        if not genre_matrix.empty:
            bench_pos = float(genre_matrix["positive_rate"].mean())
            best_row = genre_matrix.sort_values("positive_rate", ascending=False).iloc[0]
            best_diff = best_row["positive_rate"] - bench_pos
            worst_gap_df = genre_matrix.dropna(subset=["rating_gap"]).sort_values(
                "rating_gap", ascending=False
            )

            c_i1, c_i2 = st.columns(2)
            with c_i1:
                caution_note = (
                    " *(Limited player feedback. Interpret with caution.)*"
                    if best_row["player_reviews"] < LOW_PLAYER_SAMPLE_THRESHOLD
                    else ""
                )
                st.success(
                    f"**Genre to Explore — {best_row['primary_genre']}**\n\n"
                    f"Achieved **{best_row['positive_rate']:.1f}%** positive review rate "
                    f"(**{best_diff:+.1f} pp** vs. selected benchmark of {bench_pos:.1f}%) across "
                    f"**{int(best_row['games']):,}** games "
                    f"({int(best_row['player_reviews']):,} player / {int(best_row['critic_reviews']):,} critic reviews)."
                    f"{caution_note}"
                )

            with c_i2:
                if not worst_gap_df.empty:
                    gap_row = worst_gap_df.iloc[0]
                    if gap_row["rating_gap"] > 0.3:
                        st.warning(
                            f"**Expectation Risk — {gap_row['primary_genre']}**\n\n"
                            f"Critics rate this genre **{gap_row['rating_gap']:+.2f}** points higher than players "
                            f"({gap_row['avg_critic_rating']:.2f} vs. {gap_row['avg_player_rating']:.2f}). "
                            f"Avoid over-relying on press hype; check recurring complaints in the *Player Feedback* tab."
                        )
                    else:
                        st.info(
                            f"**Aligned Reception — {gap_row['primary_genre']}**\n\n"
                            f"Critic and player ratings are relatively close (gap: **{gap_row['rating_gap']:+.2f}**). "
                            f"Use player reviews in the *Player Feedback* tab to identify differentiation opportunities."
                        )
                else:
                    st.info("No critic/player pairs available in the current filter selection to compute a rating gap.")
    else:
        st.info("No review data available for the current filters.")


# =========================================================
# TAB 2: COMPETITOR BENCHMARKING (Who should we benchmark?)
# =========================================================
with tab2:
    st.subheader("Competitor Benchmarking — Who Should We Benchmark Against?")
    st.caption(
        "Select 2–5 specific games to compare player ratings, critic ratings, positive rates, "
        "and performance relative to other games in the same genre."
    )

    if not filtered.empty and "game_title" in filtered.columns:
        all_game = (
            filtered.groupby(["game_title", "primary_genre"])
            .agg(
                total_reviews=("sentiment", "count"),
                avg_rating=("rating_norm_10", "mean"),
                positive_rate=("sentiment", "mean"),
            )
            .reset_index()
        )
        all_game["positive_rate"] = all_game["positive_rate"] * 100

        u_game = (
            user_df.groupby(["game_title", "primary_genre"])
            .agg(player_rating=("rating_norm_10", "mean"))
            .reset_index()
        )
        c_game = (
            critic_df.groupby(["game_title", "primary_genre"])
            .agg(critic_rating=("rating_norm_10", "mean"))
            .reset_index()
        )

        game_stats = (
            all_game.merge(u_game, on=["game_title", "primary_genre"], how="left")
            .merge(c_game, on=["game_title", "primary_genre"], how="left")
        )
        game_stats["rating_gap"] = game_stats["critic_rating"] - game_stats["player_rating"]
        eligible_games = game_stats[game_stats["total_reviews"] >= min_reviews].copy()

        if eligible_games.empty:
            st.warning(
                f"No games have at least {min_reviews} reviews in the current filters. "
                f"Lower 'Min Reviews per Game' in the sidebar."
            )
        else:
            default_picks = eligible_games.sort_values("total_reviews", ascending=False)[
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
                    "game_title", "primary_genre", "avg_rating", "player_rating",
                    "critic_rating", "positive_rate", "total_reviews", "rating_gap",
                ]].rename(columns={
                    "game_title": "Game",
                    "primary_genre": "Genre",
                    "avg_rating": "Avg Rating",
                    "player_rating": "Player Rating",
                    "critic_rating": "Critic Rating",
                    "positive_rate": "Positive Rate (%)",
                    "total_reviews": "Reviews",
                    "rating_gap": "Gap (Critic−Player)",
                })
                st.dataframe(
                    display_comp.round(2),
                    use_container_width=True,
                    hide_index=True,
                )

                # Comparison vs Genre Average (ignores sidebar Game Title filter & excludes selected game)
                st.markdown("#### Selected Game vs. Genre Average")
                focus_game = st.selectbox("Choose a game to benchmark against its genre:", comp_games)
                f_row = comp_df[comp_df["game_title"] == focus_game].iloc[0]
                f_genre = f_row["primary_genre"]

                genre_peers = scope_no_game[
                    (scope_no_game["primary_genre"] == f_genre)
                    & (scope_no_game["game_title"] != focus_game)
                ]
                peer_game_count = int(genre_peers["game_title"].nunique())

                if not genre_peers.empty and peer_game_count > 0:
                    g_avg_rating = genre_peers["rating_norm_10"].mean()
                    g_avg_pos = genre_peers["sentiment"].mean() * 100

                    bench_table = pd.DataFrame([
                        {
                            "Metric": "Average Rating (0–10)",
                            "Selected Game": round(float(f_row["avg_rating"]), 2),
                            "Genre Average": round(float(g_avg_rating), 2),
                            "Difference": f"{f_row['avg_rating'] - g_avg_rating:+.2f}",
                        },
                        {
                            "Metric": "Positive Rate (%)",
                            "Selected Game": round(float(f_row["positive_rate"]), 1),
                            "Genre Average": round(float(g_avg_pos), 1),
                            "Difference": f"{f_row['positive_rate'] - g_avg_pos:+.1f} pp",
                        },
                    ])
                    st.dataframe(bench_table, use_container_width=True, hide_index=True)
                    st.caption(
                        f"Benchmark based on **{peer_game_count:,}** other games in **{f_genre}** "
                        f"(respects Year, Reviewer Type, and Genre filters; unaffected by sidebar Game Title filter)."
                    )
                else:
                    st.info(f"Not enough other games in **{f_genre}** under the current filters to compute a peer average.")

            st.divider()
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                st.subheader("Top 10 Games by Satisfaction")
                top_sat = (
                    eligible_games.sort_values(
                        ["positive_rate", "avg_rating", "total_reviews"],
                        ascending=[False, False, False],
                    )
                    .head(10)[["game_title", "primary_genre", "avg_rating", "positive_rate", "total_reviews"]]
                    .rename(columns={
                        "game_title": "Game",
                        "primary_genre": "Genre",
                        "avg_rating": "Avg Rating",
                        "positive_rate": "Positive %",
                        "total_reviews": "Reviews",
                    })
                )
                st.dataframe(top_sat.round(2), use_container_width=True, hide_index=True)

            with col_b2:
                st.subheader("Top 10 Games by Review Volume")
                top_vol = (
                    eligible_games.sort_values("total_reviews", ascending=False)
                    .head(10)[["game_title", "primary_genre", "avg_rating", "positive_rate", "total_reviews"]]
                    .rename(columns={
                        "game_title": "Game",
                        "primary_genre": "Genre",
                        "avg_rating": "Avg Rating",
                        "positive_rate": "Positive %",
                        "total_reviews": "Reviews",
                    })
                )
                st.dataframe(top_vol.round(2), use_container_width=True, hide_index=True)
    else:
        st.info("No review data available for competitor benchmarking.")


# =========================================================
# TAB 3: PLAYER FEEDBACK ANALYSIS (What should we improve?)
# =========================================================
with tab3:
    st.subheader("Feedback Analysis — What Should We Improve First?")

    feedback_source = st.radio(
        "Feedback Source",
        options=["Players", "Critics", "Both"],
        index=0,
        horizontal=True,
        help="Defaults to Players so critic reviews (95%+ of the dataset) do not dominate player pain points.",
    )

    if feedback_source == "Players":
        fb_base = scope_all_types[scope_all_types["reviewer_type"] == "User"].copy()
    elif feedback_source == "Critics":
        fb_base = scope_all_types[scope_all_types["reviewer_type"] == "Critic"].copy()
    else:
        fb_base = scope_all_types.copy()

    st.caption(
        f"Showing keyword-based topic tagging on negative reviews (`sentiment == 0`) from **{feedback_source}**. "
        "One review can mention multiple topics; keyword presence indicates topic mention rather than proven causation."
    )

    neg_reviews = fb_base[fb_base["sentiment"] == 0].copy()
    if neg_reviews.empty:
        st.info(f"No negative reviews from **{feedback_source}** match the current filter selection.")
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
            f"**Top Development Priority ({feedback_source}) — {top_topic['Feedback Topic']}**\n\n"
            f"Mentioned in **{top_topic['Share of Negative Reviews (%)']:.1f}%** "
            f"({int(top_topic['Negative Mentions']):,} of {total_neg:,}) negative reviews "
            f"under the current filters. **Recommended Action:** {top_topic['Suggested Action']}"
        )

        f_col1, f_col2 = st.columns([1.2, 1.8])
        with f_col1:
            st.markdown("#### Mentioned Topics in Negative Reviews")
            chart_df = topic_df.set_index("Feedback Topic")["Share of Negative Reviews (%)"]
            st.bar_chart(chart_df)

        with f_col2:
            st.markdown("#### Development Priorities")
            st.dataframe(topic_df, use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("#### Explore Real Negative Reviews by Topic")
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
                c for c in ["game_title", "primary_genre", "reviewer_type", "rating_norm_10", "review_year", "review_text"]
                if c in matched_reviews.columns
            ]
            st.dataframe(
                matched_reviews[show_cols].head(10),
                use_container_width=True,
                hide_index=True,
            )


# =========================================================
# TAB 4: MODEL PERFORMANCE & DATA QUALITY
# =========================================================
with tab4:
    st.subheader("Model Performance & Data Quality")
    st.caption(
        "Full-dataset technical summary. Pipeline: MongoDB Atlas → PySpark ETL & MLlib → Streamlit Dashboard."
    )

    models_info = metrics.get("models", {})
    if models_info:
        ml_df = pd.DataFrame(models_info).T.reset_index().rename(columns={"index": "Model"})
        best_model_name = max(models_info.keys(), key=lambda k: models_info[k].get("accuracy", 0))
        best_model = models_info[best_model_name]
        majority_base = metrics.get("majority_baseline", metrics.get("positive_ratio"))

        # Top KPI summary for Model Evaluation
        mk1, mk2, mk3, mk4 = st.columns(4)
        mk1.metric(
            f"Best Model ({best_model_name})",
            f"{best_model.get('accuracy', 0) * 100:.2f}%",
            f"{(best_model.get('accuracy', 0) - majority_base) * 100:+.2f} pp vs. Baseline"
            if majority_base is not None else None,
        )
        mk2.metric(
            "Majority-Class Baseline",
            f"{majority_base * 100:.2f}%" if majority_base is not None else "N/A",
            help="Accuracy achieved by always predicting the majority class (Positive).",
        )
        mk3.metric(
            "Weighted F1 Score",
            f"{best_model.get('f1', 0):.4f}",
        )
        neg_rec = best_model.get("negative_recall")
        mk4.metric(
            "Negative Class Recall",
            f"{neg_rec * 100:.2f}%" if neg_rec is not None else "Run Cell 5 in Stage 2",
            help="Share of actual negative reviews correctly identified by the best model.",
        )

        m_col1, m_col2 = st.columns([1.2, 1.8])
        with m_col1:
            st.markdown("#### PySpark MLlib Evaluation")
            st.dataframe(ml_df, use_container_width=True, hide_index=True)
            raw_cnt = metrics.get("raw_count", 0)
            clean_cnt = metrics.get("clean_count", 0)
            st.caption(f"Dataset Size: {raw_cnt:,} raw records → {clean_cnt:,} cleaned records")
        with m_col2:
            plot_metrics = [c for c in ["accuracy", "f1", "negative_recall"] if c in ml_df.columns]
            if plot_metrics:
                st.markdown("#### Model Comparison")
                ml_long = ml_df.melt(
                    id_vars="Model",
                    value_vars=plot_metrics,
                    var_name="Metric",
                    value_name="Score",
                )
                bar = (
                    alt.Chart(ml_long)
                    .mark_bar()
                    .encode(
                        x=alt.X("Model:N", title="Model", axis=alt.Axis(labelAngle=0)),
                        xOffset="Metric:N",
                        y=alt.Y("Score:Q", title="Score (0–1)", scale=alt.Scale(domain=[0, 1])),
                        color=alt.Color("Metric:N", title="Metric"),
                        tooltip=["Model:N", "Metric:N", alt.Tooltip("Score:Q", format=".4f")],
                    )
                    .properties(height=280)
                )
                st.altair_chart(bar, use_container_width=True)

        # Confusion Matrix display (exported by Stage 2 Cell 5 into stage2_metrics.json)
        if "confusion_matrix" in metrics:
            st.markdown(f"#### Confusion Matrix ({best_model_name})")
            cm_df = pd.DataFrame(metrics["confusion_matrix"]).T
            st.dataframe(cm_df, use_container_width=True)
        else:
            st.caption(
                "Tip: Run Cell 5 in the Stage 2 Colab notebook to export the Confusion Matrix and "
                "Negative Class Recall into `stage2_metrics.json`."
            )
    else:
        st.warning("stage2_metrics.json not found. Run Stage 2 to populate evaluation metrics.")

    st.info(
        "**Data & Model Limitations:**\n"
        "- **Offline Model Evaluation:** The `sentiment` field used in Tabs 1–3 is the ground-truth label from the cleaned dataset. "
        "The metrics above reflect offline PySpark MLlib evaluation from Stage 2.\n"
        "- **Reviewer Imbalance:** Critic reviews account for ~95.7% of the full dataset while player reviews account for ~4.3%. "
        "Player Feedback therefore defaults to player-only reviews.\n"
        "- **Historical Scope:** Reviews span 2001–2023 and reflect historical reception rather than real-time sales or retention."
    )

    with st.expander("Preview Cleaned Dataset Sample (First 100 Rows)"):
        show_cols = [
            "game_title", "primary_genre", "reviewer_type",
            "rating_norm_10", "sentiment", "review_year", "review_len", "review_text",
        ]
        existing_cols = [c for c in show_cols if c in df.columns]
        st.dataframe(df[existing_cols].head(100), use_container_width=True, hide_index=True)
