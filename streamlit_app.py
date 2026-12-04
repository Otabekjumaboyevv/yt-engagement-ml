"""Home page of the Streamlit app: run with `streamlit run streamlit_app.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

from src import app_utils as au
from src import yt_pipeline as yp

st.set_page_config(page_title="YouTube Engagement Predictor", page_icon="▶️", layout="wide")

st.title("Will this upload engage its audience?")
st.markdown(
    "Predicting **high-engagement YouTube videos** from information a creator controls "
    "*before* publishing: title, description, duration, tags, category, language and upload time."
)

raw = au.load_raw()
data, log, (tr, va, te), _ = au.default_data()
results = au.load_results()
test_metrics = au.load_csv("test_metrics.csv")
final = au.final_model_name()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Videos in the dataset", f"{len(raw):,}")
c2.metric("Videos after cleaning", f"{len(data):,}")
c3.metric("Topics", data["topic"].nunique())
if test_metrics is not None and au.NAMES[final] in test_metrics.index:
    c4.metric(f"Final model: {au.NAMES[final]}",
              f"ROC-AUC {test_metrics.loc[au.NAMES[final], 'ROC-AUC']:.3f}",
              help="Measured once on the held-out test set (channels never seen in training)")

st.subheader("The question")
st.markdown(
    """
A video is **high-engagement** when its *engagement rate* (likes + comments per view) is in the
**top 25% of videos on the same topic**. A rate, rather than raw views, rewards videos that connect
with whoever watched them, not just channels with large audiences. Comparing within a topic stops
the model from learning shortcuts such as "gaming audiences always comment more".

Only upload-time information is used as input. Views, likes and comments happen after upload, so
they define the target but are never inputs (no leakage).
"""
)

st.subheader("How to use this app")
st.markdown(
    """
| Page | What you can do |
|---|---|
| **Data Exploration** | Filter by topic and format; explore distributions, outliers, correlations and data-quality problems |
| **Preprocessing** | Switch each cleaning rule on or off, change the thresholds, and see the effect on the data and the target |
| **Model Training** | Choose an algorithm and its hyperparameters, train it, and see validation results |
| **Predict a Video** | Describe a planned upload and get its probability of being high-engagement, with what-if analysis |
| **Evaluation Dashboard** | Test-set results of the tuned models: metrics, curves, confusion matrix, per-topic performance, feature importance |
"""
)

st.subheader("Dataset")
st.markdown(
    "Nawani, T. (2026) *YouTube Video Metadata*. Mendeley Data, V1. "
    "doi: [10.17632/4gf2nhbr9d.1](https://doi.org/10.17632/4gf2nhbr9d.1). Licence: CC BY 4.0. "
    "Collected with the YouTube Data API v3 across eight search topics."
)
st.caption("6COSC017C Machine Learning and Data Analytics, Coursework 1, student ID 00017859.")
