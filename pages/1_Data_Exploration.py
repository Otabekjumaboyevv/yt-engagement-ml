"""Page 1: interactive exploratory data analysis."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src import app_utils as au
from src import yt_pipeline as yp

st.set_page_config(page_title="Data Exploration", page_icon="📊", layout="wide")
st.title("Data exploration")

raw = au.load_raw().copy()
raw["engagement_rate"] = np.where(raw["view_count"] > 0,
                                  (raw["like_count"] + raw["comment_count"]) / raw["view_count"].clip(lower=1),
                                  np.nan)
raw["format"] = np.where(raw["duration_seconds"] <= 60, "Short (≤60 s)", "Long-form")
raw["category"] = raw["category_id"].map(yp.CATEGORY_NAMES).fillna("Other")

with st.sidebar:
    st.header("Filters")
    topics = st.multiselect("Topics", sorted(raw["query"].unique()), default=sorted(raw["query"].unique()))
    fmt = st.radio("Format", ["All", "Short (≤60 s)", "Long-form"], index=0)

view = raw[raw["query"].isin(topics)]
if fmt != "All":
    view = view[view["format"] == fmt]
st.caption(f"Showing {len(view):,} of {len(raw):,} videos.")
if view.empty:
    st.warning("No videos match the filters.")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Overview", "Distributions & outliers", "Engagement drivers", "Correlations", "Data quality"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Videos", f"{len(view):,}")
    c2.metric("Channels", f"{view['channel_title'].nunique():,}")
    c3.metric("Median views", f"{view['view_count'].median():,.0f}")
    c4.metric("Median engagement rate", f"{view['engagement_rate'].median() * 100:.2f}%")
    st.markdown("**Sample rows**")
    st.dataframe(view.drop(columns=["description", "thumbnail_url"]).head(50))
    st.markdown("**Summary statistics: central tendency and spread**")
    num = [c for c in view.select_dtypes("number").columns if c != "category_id"]
    desc = view[num].describe().T
    desc["variance"] = view[num].var()
    desc["skewness"] = view[num].skew()
    st.dataframe(desc.rename(columns={"50%": "median"})[["mean", "median", "std", "variance", "min", "max", "skewness"]])

with tab2:
    options = ["duration_seconds", "view_count", "like_count", "comment_count", "engagement_rate",
               "tags_count", "title_length", "title_uppercase_ratio", "description_length",
               "publish_hour", "title_sentiment"]
    col = st.selectbox("Variable", options, index=0)
    log = st.checkbox("Log10 scale (recommended for skewed counts)",
                      value=col in ["duration_seconds", "view_count", "like_count", "comment_count", "engagement_rate"])
    series = view[col].dropna()
    if log:
        series = np.log10(series[series > 0])
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    sns.histplot(series, bins=50, ax=axes[0], color="#4C72B0")
    axes[0].set_title(("log10 " if log else "") + col)
    sns.boxplot(x=series, ax=axes[1], color="#8FB3D9", fliersize=2)
    axes[1].set_title("Box plot (points beyond the whiskers = IQR outliers)")
    au.show(fig)
    s = view[col].dropna()
    q1, q3 = s.quantile([.25, .75])
    n_out = int(((s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))).sum())
    st.info(f"IQR rule: {n_out:,} outliers ({n_out / len(s):.1%}) on the raw scale. Skewness = {s.skew():.2f}. "
            "Extreme durations and view counts are real (long streams, viral videos), so they are "
            "log-transformed rather than deleted.")

with tab3:
    by = st.selectbox("Compare engagement rate by", ["query", "category", "format", "publish_weekday", "publish_hour"])
    p = view[view["engagement_rate"] > 0]
    fig, ax = plt.subplots(figsize=(11, 4))
    if by == "publish_hour":
        med = p.groupby(by)["engagement_rate"].median() * 100
        ax.plot(med.index, med.values, marker="o")
        ax.set_ylabel("median engagement %")
    else:
        order = p.groupby(by)["engagement_rate"].median().sort_values().index
        if by == "category":
            order = [c for c in order if (p["category"] == c).sum() >= 20]
        sns.boxplot(data=p[p[by].isin(order)], y=by, x=np.log10(p.loc[p[by].isin(order), "engagement_rate"]),
                    order=order, ax=ax, color="#8FB3D9", fliersize=1.5)
        ax.set_xlabel("log10(engagement rate)")
    ax.set_title(f"Engagement rate by {by}")
    au.show(fig)
    st.caption("Engagement rate = (likes + comments) / views. Groups with fewer than 20 videos are hidden.")

with tab4:
    default_cols = ["engagement_rate", "view_count", "like_count", "duration_seconds", "tags_count",
                    "title_length", "title_word_count", "title_uppercase_ratio", "description_length",
                    "description_word_count", "publish_hour"]
    cols = st.multiselect("Variables", [c for c in view.select_dtypes("number").columns if c != "category_id"],
                          default=default_cols)
    method = st.radio("Method", ["spearman", "pearson"], horizontal=True,
                      help="Spearman (rank-based) suits skewed data with outliers")
    if len(cols) >= 2:
        corr = view[cols].corr(method=method)
        fig, ax = plt.subplots(figsize=(10, 7.5))
        sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
                    annot_kws={"size": 7}, ax=ax)
        au.show(fig)

with tab5:
    st.markdown("Every pre-computed column was recomputed from the raw text to check it.")
    title = raw["title"].fillna("")
    true_emoji = title.apply(yp.count_emoji)
    checks = pd.DataFrame({
        "check": ["title_length matches the title", "has_question_mark matches the title",
                  "emoji_count matches the real emoji count"],
        "% rows agree": [(title.str.len() == raw["title_length"]).mean() * 100,
                         (title.str.contains("?", regex=False).astype(int) == raw["has_question_mark"]).mean() * 100,
                         (true_emoji == raw["emoji_count"]).mean() * 100],
    })
    st.dataframe(checks)
    st.warning("`emoji_count` is mislabelled: it mostly counts punctuation and symbols. "
               "The model uses two corrected features instead (real emoji, and punctuation).")
    issues = pd.DataFrame({
        "problem": ["0 views but likes > 0 (YouTube Movies)", "0-second duration (live streams)",
                    "0 likes despite 1,000+ views (hidden likes)", "Missing description"],
        "videos": [int(((raw["view_count"] == 0) & (raw["like_count"] > 0)).sum()),
                   int((raw["duration_seconds"] == 0).sum()),
                   int(((raw["like_count"] == 0) & (raw["view_count"] >= 1000)).sum()),
                   int(raw["description"].isna().sum())],
        "treatment": ["removed (impossible)", "removed (not finished)", "removed (wrong rate)",
                      "treated as empty text + has_description flag"],
    })
    st.dataframe(issues)
