"""Page 4: predict a planned upload (inference) with what-if analysis."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import app_utils as au
from src import yt_pipeline as yp

st.set_page_config(page_title="Predict a Video", page_icon="🔮", layout="wide")
st.title("Predict a planned upload")
st.markdown("Describe a video **before** you publish it. The model estimates the probability that it "
            "will be in the top 25% of its topic for engagement rate (likes + comments per view).")

models, thresholds = au.tuned_models()
final = au.final_model_name()
choices = {f"Tuned {au.NAMES[k]}" + (" (final model)" if k == final else ""): ("tuned", k)
           for k in ["rf", "hgb", "logreg"]}
if "trained" in st.session_state:
    t = st.session_state["trained"]
    choices[f"My model from the Training page ({au.NAMES[t['name']]})"] = ("session", None)
label = st.selectbox("Model", list(choices), index=list(choices).index(
    next(k for k in choices if "(final model)" in k)))
kind, key = choices[label]
if kind == "tuned":
    model, threshold = models[key], thresholds[key]
else:
    model, threshold = st.session_state["trained"]["model"], st.session_state["trained"]["threshold"]

data, _, _, _ = au.default_data()
cat_options = {v: k for k, v in yp.CATEGORY_NAMES.items()}
languages = ["en", "hi", "bn", "id", "fr", "ja", "ko", "ms", "es", "de", "ru", "pt", "other"]

with st.form("video"):
    title = st.text_input("Title", "I Tried Editing a Video in 24 Hours! (Full Workflow)")
    description = st.text_area("Description", "My full editing workflow in DaVinci Resolve.\n"
                               "Timestamps below. #editing #davinciresolve\nhttps://example.com", height=110)
    c1, c2, c3, c4 = st.columns(4)
    minutes = c1.number_input("Duration: minutes", 0, 600, 12)
    seconds = c2.number_input("Duration: seconds", 0, 59, 30)
    tags = c3.number_input("Number of tags", 0, 100, 12)
    topic = c4.selectbox("Topic", yp.TOPICS, index=yp.TOPICS.index("technology"))
    c5, c6, c7, c8 = st.columns(4)
    category = c5.selectbox("YouTube category", list(cat_options), index=list(cat_options).index("Science & Technology"))
    language = c6.selectbox("Default language", languages, index=0)
    weekday = c7.selectbox("Upload day", yp.WEEKDAYS, index=5)
    hour = c8.slider("Upload hour (UTC)", 0, 23, 14)
    submitted = st.form_submit_button("Predict", type="primary")

duration = int(minutes) * 60 + int(seconds)
if duration <= 0:
    st.warning("Duration must be at least 1 second.")
    st.stop()

row = yp.features_for_new_video(title, description, duration, tags, cat_options[category],
                                topic, language, weekday, hour)
proba = float(model.predict_proba(row)[:, 1][0])
base = data.loc[data["topic"] == topic, yp.TARGET].mean()

c1, c2, c3 = st.columns(3)
c1.metric("Probability of high engagement", f"{proba:.0%}", delta=f"{(proba - base) * 100:+.0f} pts vs topic base rate")
c2.metric("Prediction", "High-engagement" if proba >= threshold else "Normal",
          help=f"Decision threshold {threshold:.2f} (chosen on validation data to maximise F1)")
c3.metric(f"Base rate for '{topic}'", f"{base:.0%}")
st.progress(min(max(proba, 0.0), 1.0))
st.caption("The probability ranks uploads; it is not a guarantee. On the test set the final model's "
           "precision was well above the base rate, but many high-engagement videos were still missed. "
           "Channel audience and video quality, which the model cannot see, matter a lot.")

with st.expander("Features the model sees for this video"):
    st.dataframe(row.T.rename(columns={0: "value"}).astype(str))

st.subheader("What if you changed one thing?")
tab1, tab2, tab3 = st.tabs(["Upload hour", "Duration", "Tags"])


def sweep(column_values, builder):
    rows = pd.concat([builder(v) for v in column_values], ignore_index=True)
    return model.predict_proba(rows)[:, 1]


with tab1:
    hours = list(range(24))
    p = sweep(hours, lambda h: yp.features_for_new_video(title, description, duration, tags, cat_options[category],
                                                         topic, language, weekday, h))
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(hours, p * 100, marker="o"); ax.axvline(hour, color="grey", ls="--")
    ax.axhline(threshold * 100, color="#C44E52", ls=":", label="decision threshold")
    ax.set(xlabel="upload hour (UTC)", ylabel="probability %", title="Predicted probability by upload hour"); ax.legend()
    au.show(fig)
with tab2:
    durs = [15, 30, 45, 60, 90, 180, 300, 480, 600, 900, 1200, 1800, 2700, 3600, 5400]
    p = sweep(durs, lambda d: yp.features_for_new_video(title, description, d, tags, cat_options[category],
                                                        topic, language, weekday, hour))
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(durs, p * 100, marker="o"); ax.set_xscale("log"); ax.axvline(duration, color="grey", ls="--")
    ax.axhline(threshold * 100, color="#C44E52", ls=":", label="decision threshold")
    ax.set(xlabel="duration in seconds (log scale)", ylabel="probability %", title="Predicted probability by duration"); ax.legend()
    au.show(fig)
with tab3:
    tag_vals = [0, 1, 3, 5, 10, 15, 20, 30, 40]
    p = sweep(tag_vals, lambda t: yp.features_for_new_video(title, description, duration, t, cat_options[category],
                                                            topic, language, weekday, hour))
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(tag_vals, p * 100, marker="o"); ax.axvline(tags, color="grey", ls="--")
    ax.axhline(threshold * 100, color="#C44E52", ls=":", label="decision threshold")
    ax.set(xlabel="number of tags", ylabel="probability %", title="Predicted probability by number of tags"); ax.legend()
    au.show(fig)
st.caption("What-if curves show the model's learned associations, not proven causes.")
