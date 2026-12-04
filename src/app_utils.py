"""Cached data and model helpers shared by the Streamlit pages."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src import yt_pipeline as yp

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "youtube_video_metadata.csv"
ART_DIR = ROOT / "artifacts"
FIG_DIR = ROOT / "figures"

DEFAULT_SETTINGS = {
    "rules": list(yp.CLEANING_RULES),
    "min_views": yp.MIN_VIEWS,
    "min_age_days": yp.MIN_AGE_DAYS,
    "top_share": yp.TOP_SHARE,
}
COLORS = {"baseline": "grey", "logreg": "#4C72B0", "rf": "#55A868", "hgb": "#C44E52"}
NAMES = {"baseline": "Baseline", "logreg": "Logistic Regression",
         "rf": "Random Forest", "hgb": "Gradient Boosting"}


def settings() -> dict:
    """Preprocessing choices made on the Preprocessing page (or the defaults)."""
    return st.session_state.get("prep_settings", DEFAULT_SETTINGS)


@st.cache_data(show_spinner=False)
def load_raw() -> pd.DataFrame:
    return yp.load_raw(DATA_PATH)


@st.cache_data(show_spinner=False)
def load_results() -> dict:
    path = ART_DIR / "results.json"
    return json.loads(path.read_text()) if path.exists() else {}


@st.cache_data(show_spinner=False)
def load_csv(name: str) -> pd.DataFrame | None:
    path = ART_DIR / name
    return pd.read_csv(path, index_col=0) if path.exists() else None


@st.cache_data(show_spinner="Preparing the data...")
def prepared_data(rules: tuple, min_views: int, min_age_days: float, top_share: float):
    """Clean, engineer features, split by channel and label. Returns (data, log, split, thresholds)."""
    data, log = yp.prepare(load_raw(), rules=list(rules), min_views=min_views,
                           min_age_days=min_age_days)
    tr, va, te = yp.split_by_channel(data)
    thresholds = yp.fit_topic_thresholds(data.loc[tr], top_share)
    data = yp.add_target(data, thresholds)
    return data, log, (list(tr), list(va), list(te)), thresholds


def current_data():
    s = settings()
    return prepared_data(tuple(s["rules"]), int(s["min_views"]), float(s["min_age_days"]),
                         float(s["top_share"]))


def default_data():
    s = DEFAULT_SETTINGS
    return prepared_data(tuple(s["rules"]), int(s["min_views"]), float(s["min_age_days"]),
                         float(s["top_share"]))


def tuned_params(name: str) -> dict:
    params = load_results().get("best_params", {}).get(name, {})
    clean = {}
    for k, v in params.items():
        if isinstance(v, float) and v.is_integer() and k.endswith(("min_samples_leaf", "max_depth", "max_leaf_nodes")):
            v = int(v)
        clean[k] = v
    return clean


@st.cache_resource(show_spinner="Training the tuned models (first visit only)...")
def tuned_models():
    """Re-train every tuned model on the default training split (a few seconds)."""
    data, _, (tr, va, te), _ = default_data()
    X, y = data[yp.FEATURES], data[yp.TARGET]
    models, thresholds = {}, load_results().get("decision_thresholds", {})
    for name in ["baseline", "logreg", "rf", "hgb"]:
        model = yp.make_model(name, tuned_params(name) if name != "baseline" else None)
        models[name] = model.fit(X.loc[tr], y.loc[tr])
        if name not in thresholds:
            p = model.predict_proba(X.loc[va])[:, 1]
            thresholds[name] = yp.best_f1_threshold(y.loc[va], p)
    return models, thresholds


def final_model_name() -> str:
    return load_results().get("final_model", "rf")


def show(fig):
    st.pyplot(fig)
    plt.close(fig)
