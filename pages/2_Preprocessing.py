"""Page 2: preprocessing choices and their effect."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src import app_utils as au
from src import yt_pipeline as yp

st.set_page_config(page_title="Preprocessing", page_icon="🧹", layout="wide")
st.title("Preprocessing choices")
st.markdown(
    "Change the cleaning rules and the target definition below. The **Model Training** page uses "
    "these settings. The **Evaluation Dashboard** always shows the tuned models with the default "
    "settings that were evaluated in the notebook."
)

current = au.settings()
with st.form("prep"):
    st.subheader("1. Cleaning rules")
    reasons = {
        "Duplicate video_id": "Same video listed twice",
        "Duplicate upload": "Same title, channel and duration (re-upload)",
        "Hidden view counts": "0 views but likes > views (YouTube Movies titles)",
        "Zero duration": "Live streams still in progress",
        "Fewer than 1,000 views": "Engagement rate too noisy with few viewers",
        "Hidden like counts": "0 likes despite 1,000+ views",
        "Younger than 1 day": "Early fans inflate the rate in the first hours",
    }
    cols = st.columns(2)
    chosen = []
    for i, rule in enumerate(yp.CLEANING_RULES):
        with cols[i % 2]:
            if st.checkbox(f"{rule}: {reasons[rule]}", value=rule in current["rules"]):
                chosen.append(rule)
    st.subheader("2. Thresholds")
    c1, c2, c3 = st.columns(3)
    min_views = c1.slider("Minimum views", 0, 10000, int(current["min_views"]), step=250)
    min_age = c2.slider("Minimum video age (days)", 0.0, 7.0, float(current["min_age_days"]), step=0.5)
    top_share = c3.slider("High-engagement = top share within topic", 0.10, 0.50,
                          float(current["top_share"]), step=0.05)
    a, b = st.columns(2)
    apply = a.form_submit_button("Apply settings")
    reset = b.form_submit_button("Reset to the notebook's settings")

if apply:
    st.session_state["prep_settings"] = {"rules": chosen, "min_views": min_views,
                                         "min_age_days": min_age, "top_share": top_share}
if reset:
    st.session_state["prep_settings"] = dict(au.DEFAULT_SETTINGS)

data, log, (tr, va, te), thresholds = au.current_data()

st.subheader("Effect of the cleaning rules")
log_df = pd.DataFrame(log)
c1, c2 = st.columns([3, 2])
c1.dataframe(log_df)
c2.metric("Videos kept", f"{len(data):,}", delta=f"{len(data) - len(au.load_raw()):,} removed")
c2.metric("Training / validation / test", f"{len(tr):,} / {len(va):,} / {len(te):,}")
c2.caption("Split by channel: no channel appears in more than one part.")

st.subheader("Error correction and missing values")
st.markdown(
    "* The supplied `emoji_count` counts punctuation too, so it is **replaced** by `title_emoji_count` "
    "(real emoji) and `title_punct_count` (punctuation and symbols).\n"
    "* Missing descriptions are **empty**, not lost: they become empty text plus a `has_description` flag.\n"
    "* `title_word_count` and `description_word_count` are dropped as redundant (ρ > 0.8 with the lengths); "
    "`title_sentiment` is dropped because it cannot be recomputed for a new video."
)

st.subheader("Target: high-engagement threshold per topic (learned on training data only)")
th = pd.DataFrame({"cut-off engagement %": pd.Series(thresholds) * 100})
th["share high-engagement (all data) %"] = data.groupby("topic")[yp.TARGET].mean() * 100
c1, c2 = st.columns([2, 3])
c1.dataframe(th.round(2))
fig, ax = plt.subplots(figsize=(7, 3.5))
balance = pd.Series({"train": data.loc[tr, yp.TARGET].mean(), "validation": data.loc[va, yp.TARGET].mean(),
                     "test": data.loc[te, yp.TARGET].mean()}) * 100
balance.plot.bar(ax=ax, color=["#4C72B0", "#DD8452", "#55A868"], rot=0)
ax.set_ylabel("% high-engagement"); ax.set_title("Class balance in each split")
with c2:
    au.show(fig)

st.subheader("Model inputs (upload-time information only)")
c1, c2 = st.columns(2)
c1.markdown("**Numeric features**\n\n" + "\n".join(f"* `{f}`" for f in yp.NUMERIC_FEATURES))
c2.markdown("**Categorical features** (one-hot encoded; categories with fewer than 20 training videos grouped)\n\n"
            + "\n".join(f"* `{f}`" for f in yp.CATEGORICAL_FEATURES))
c2.markdown("**Never used as inputs (leakage):** " + ", ".join(f"`{c}`" for c in yp.LEAKAGE_COLS + yp.AGE_PROXY_COLS)
            + ", `channel_title`")
feature = st.selectbox("Look at an engineered feature", yp.NUMERIC_FEATURES, index=0)
fig, ax = plt.subplots(figsize=(10, 3.2))
sns.histplot(data=data, x=feature, hue=yp.TARGET, bins=40, stat="density", common_norm=False, ax=ax)
ax.set_title(f"{feature}: distribution for normal (0) vs high-engagement (1) videos")
au.show(fig)

st.subheader("Scaling and encoding")
prep = yp.build_preprocessor(scale=True).fit(data.loc[tr, yp.FEATURES])
st.markdown(
    f"Inside each model pipeline: median imputation → `StandardScaler` (Logistic Regression only; trees "
    f"do not need it) → one-hot encoding. Result: **{prep.transform(data.loc[tr, yp.FEATURES]).shape[1]} model "
    f"columns** from {len(yp.FEATURES)} inputs. The pipeline is refitted on the training data only."
)
st.dataframe(data.loc[tr, yp.FEATURES].head(10))
