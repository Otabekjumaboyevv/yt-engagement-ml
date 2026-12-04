"""Shared data pipeline for the YouTube engagement project.

The Jupyter notebook performs these steps cell by cell (with explanations and
outputs) and then checks that its result is identical to this module. The
Streamlit app and the unit tests import this module, so every part of the
project cleans the data, builds the features and defines the target in
exactly the same way.

Question: from information a creator controls at upload time (title,
description, duration, tags, category, timing), can we predict whether a
video becomes "high-engagement", i.e. its engagement rate (likes + comments
per view) is in the top 25% of videos on the same topic?
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "high_engagement"
GROUP_COL = "channel_title"   # used only to split the data, never as an input
MIN_AGE_DAYS = 1.0            # newest videos: early fans inflate the engagement rate
MIN_VIEWS = 1000              # below this, one like changes the rate too much
TOP_SHARE = 0.25              # top 25% engagement rate within a topic = positive class

# Columns that describe what happened AFTER upload. Using them as inputs would
# leak the answer into the model, so they are never features.
LEAKAGE_COLS = [
    "view_count", "like_count", "comment_count",
    "like_view_ratio", "comment_view_ratio", "trending_score",
]
# Calendar columns that mostly encode the video's age (older videos have had
# more time to collect views), so they are excluded as well.
AGE_PROXY_COLS = ["publish_year", "publish_month", "publish_day"]

# Official YouTube Data API category ids.
CATEGORY_NAMES = {
    1: "Film & Animation", 2: "Autos & Vehicles", 10: "Music",
    15: "Pets & Animals", 17: "Sports", 19: "Travel & Events", 20: "Gaming",
    22: "People & Blogs", 23: "Comedy", 24: "Entertainment",
    25: "News & Politics", 26: "Howto & Style", 27: "Education",
    28: "Science & Technology", 29: "Nonprofits & Activism", 30: "Movies",
}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
            "Saturday", "Sunday"]
TOPICS = ["AI", "education", "gaming", "movies", "music", "news",
          "sports", "technology"]

NUMERIC_FEATURES = [
    "log_duration", "is_short", "log_tags_count", "has_tags",
    "title_length", "title_uppercase_ratio", "has_question_mark",
    "has_exclamation", "has_number", "title_emoji_count", "title_punct_count",
    "has_description", "log_description_length", "desc_url_count",
    "desc_hashtag_count", "has_shorts_tag", "hour_sin", "hour_cos",
]
CATEGORICAL_FEATURES = ["topic", "category", "language", "publish_weekday"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Emoji code-point blocks (pictographs, dingbats, misc symbols, arrows/stars).
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF⌀-⏿☀-➿⬀-⯿]")
URL_RE = re.compile(r"https?://", re.IGNORECASE)
HASHTAG_RE = re.compile(r"#\w+")
SHORTS_RE = re.compile(r"#shorts?\b", re.IGNORECASE)


# --------------------------------------------------------------------------
# 1. Loading and cleaning
# --------------------------------------------------------------------------
def load_raw(path) -> pd.DataFrame:
    """Read the Mendeley CSV exactly as downloaded."""
    return pd.read_csv(path)


def count_emoji(text: str) -> int:
    """Number of real emoji characters in a string."""
    return len(EMOJI_RE.findall(text))


def count_punct(text: str) -> int:
    """Punctuation and symbol characters that are not emoji (| - : ! ...)."""
    return sum(
        1 for ch in text
        if unicodedata.category(ch)[0] in ("P", "S") and not EMOJI_RE.match(ch)
    )


CLEANING_RULES = ["Duplicate video_id", "Duplicate upload", "Hidden view counts",
                  "Zero duration", "Fewer than 1,000 views", "Hidden like counts",
                  "Younger than 1 day"]


def clean(df: pd.DataFrame, min_age_days: float = MIN_AGE_DAYS,
          min_views: int = MIN_VIEWS, rules=None):
    """Remove invalid records and fix data errors.

    `rules` lists the cleaning rules to apply (default: all of CLEANING_RULES);
    the app uses it to show what each rule changes. Returns the cleaned frame
    and a log of every step with the rows removed.
    """
    active = set(CLEANING_RULES if rules is None else rules)
    log = []
    out = df.copy()
    out["published_at"] = pd.to_datetime(out["published_at"], utc=True)
    # Collection time is not given; the newest upload is the best proxy for it.
    reference_time = out["published_at"].max()
    out["age_days"] = (reference_time - out["published_at"]).dt.total_seconds() / 86400

    def drop(mask, step, reason):
        nonlocal out
        if step not in active:
            log.append({"step": step, "rows_removed": 0, "rows_left": len(out),
                        "reason": "(rule switched off)"})
            return
        n = int(mask.sum())
        out = out.loc[~mask].copy()
        log.append({"step": step, "rows_removed": n, "rows_left": len(out), "reason": reason})

    drop(out["video_id"].duplicated(), "Duplicate video_id", "Same video listed twice")
    drop(out.duplicated(["title", GROUP_COL, "duration_seconds"]),
         "Duplicate upload", "Same title, channel and duration (re-upload)")
    drop((out["view_count"] == 0) | (out["like_count"] > out["view_count"]),
         "Hidden view counts",
         "0 views but likes > views (paid 'YouTube Movies' titles hide view counts)")
    drop(out["duration_seconds"] <= 0, "Zero duration",
         "Live streams still in progress have no final duration")
    drop(out["view_count"] < min_views, "Fewer than 1,000 views",
         "Engagement rate is too noisy (one like moves it a lot)")
    drop(out["like_count"] == 0, "Hidden like counts",
         "0 likes despite 1,000+ views means the creator hid likes")
    drop(out["age_days"] < min_age_days, "Younger than 1 day",
         "Early fans inflate the rate in the first hours")

    # Error correction: the source's 'emoji_count' actually counts punctuation
    # and symbols as well, so it is rebuilt from the title text.
    out["description"] = out["description"].fillna("")
    out["title"] = out["title"].fillna("")
    out = out.drop(columns=["emoji_count"])
    # Engagement rate: share of viewers who liked or commented (post-upload,
    # so it defines the target but is never an input).
    views = out["view_count"].where(out["view_count"] > 0)   # avoid dividing by 0 if a rule is off
    out["engagement_rate"] = (out["like_count"] + out["comment_count"]) / views
    out = out.reset_index(drop=True)
    return out, log


# --------------------------------------------------------------------------
# 2. Feature engineering (upload-time information only)
# --------------------------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build model inputs from information known at upload time."""
    out = df.copy()
    title = out["title"].fillna("").astype(str)
    desc = out["description"].fillna("").astype(str)

    out["title_length"] = title.str.len()
    out["title_uppercase_ratio"] = title.apply(
        lambda s: sum(c.isupper() for c in s) / len(s) if len(s) else 0.0).round(2)
    out["has_question_mark"] = title.str.contains("?", regex=False).astype(int)
    out["has_exclamation"] = title.str.contains("!", regex=False).astype(int)
    out["has_number"] = title.str.contains(r"\d", regex=True).astype(int)
    out["title_emoji_count"] = title.apply(count_emoji)
    out["title_punct_count"] = title.apply(count_punct)

    out["has_description"] = (desc.str.len() > 0).astype(int)
    out["log_description_length"] = np.log1p(desc.str.len())
    out["desc_url_count"] = desc.apply(lambda s: len(URL_RE.findall(s)))
    out["desc_hashtag_count"] = desc.apply(lambda s: len(HASHTAG_RE.findall(s)))
    out["has_shorts_tag"] = (title.str.contains(SHORTS_RE) | desc.str.contains(SHORTS_RE)).astype(int)

    out["log_duration"] = np.log10(out["duration_seconds"].clip(lower=1))
    out["is_short"] = (out["duration_seconds"] <= 60).astype(int)
    out["log_tags_count"] = np.log1p(out["tags_count"])
    out["has_tags"] = (out["tags_count"] > 0).astype(int)

    # Hour of day is circular (23:00 is next to 00:00), so encode it on a circle.
    out["hour_sin"] = np.sin(2 * np.pi * out["publish_hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["publish_hour"] / 24)

    out["topic"] = out["query"].astype(str)
    out["category"] = out["category_id"].map(CATEGORY_NAMES).fillna("Other")
    out["language"] = (out["default_language"].fillna("unknown").astype(str)
                       .str.split("-").str[0].str.lower())
    out["publish_weekday"] = out["publish_weekday"].astype(str)
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype(object)
    return out


def prepare(df_raw: pd.DataFrame, **clean_kwargs):
    """Clean + engineer features. Returns (prepared frame, cleaning log)."""
    cleaned, log = clean(df_raw, **clean_kwargs)
    return engineer_features(cleaned), log


# --------------------------------------------------------------------------
# 3. Splitting and the target
# --------------------------------------------------------------------------
def split_by_channel(df: pd.DataFrame, seed: int = RANDOM_STATE):
    """64% train / 16% validation / 20% test.

    All videos of a channel stay in the same part (a channel's popularity
    would otherwise leak from training into testing), and every part keeps the
    same mix of topics.
    """
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    trval_pos, test_pos = next(outer.split(df, df["topic"], groups=df[GROUP_COL]))
    trval = df.iloc[trval_pos]
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr_pos, val_pos = next(inner.split(trval, trval["topic"], groups=trval[GROUP_COL]))
    return trval.index[tr_pos], trval.index[val_pos], df.index[test_pos]


def fit_topic_thresholds(train_df: pd.DataFrame, top_share: float = TOP_SHARE) -> dict:
    """Engagement-rate cut-off for the top `top_share` of each topic.

    Learned from the training data only, then applied to validation and test.
    """
    q = 1 - top_share
    return train_df.groupby("topic")["engagement_rate"].quantile(q).to_dict()


def add_target(df: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    out = df.copy()
    cut = out["topic"].map(thresholds)
    out[TARGET] = (out["engagement_rate"] >= cut).astype(int)
    return out


# --------------------------------------------------------------------------
# 4. Models
# --------------------------------------------------------------------------
def build_preprocessor(scale: bool) -> ColumnTransformer:
    """Imputation (safety net for new data), optional scaling, one-hot encoding.

    Rare categories (fewer than 20 training videos) are merged into one
    'infrequent' column, learned from the training data only.
    """
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=20, sparse_output=False)),
    ]
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC_FEATURES),
        ("cat", Pipeline(cat_steps), CATEGORICAL_FEATURES),
    ])


MODEL_LABELS = {
    "baseline": "Baseline (always predicts the training base rate)",
    "logreg": "Logistic Regression",
    "rf": "Random Forest",
    "hgb": "Gradient Boosting (HistGradientBoosting)",
}


def make_model(name: str, params: dict | None = None) -> Pipeline:
    """Full pipeline = preprocessing + classifier. `params` use the 'clf__' prefix."""
    if name == "baseline":
        clf, scale = DummyClassifier(strategy="prior"), False
    elif name == "logreg":
        clf = LogisticRegression(solver="saga", max_iter=5000, random_state=RANDOM_STATE)
        scale = True  # coefficients are only comparable on a common scale
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)
        scale = False  # trees split on thresholds, so scaling changes nothing
    elif name == "hgb":
        clf = HistGradientBoostingClassifier(max_iter=300, early_stopping=False,
                                             random_state=RANDOM_STATE)
        scale = False
    else:
        raise ValueError(f"Unknown model: {name}")
    pipe = Pipeline([("prep", build_preprocessor(scale)), ("clf", clf)])
    if params:
        pipe.set_params(**params)
    return pipe


PARAM_GRIDS = {
    "logreg": {
        "clf__C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "clf__l1_ratio": [0.0, 0.5, 1.0],          # 0 = L2 (ridge), 1 = L1 (lasso)
        "clf__class_weight": [None, "balanced"],
    },
    "rf": {
        "clf__max_depth": [8, 16, None],
        "clf__min_samples_leaf": [1, 3, 10],
        "clf__max_features": ["log2", "sqrt", 0.5],
        "clf__class_weight": [None, "balanced"],
    },
    "hgb": {
        "clf__learning_rate": [0.03, 0.1],
        "clf__max_leaf_nodes": [15, 31],
        "clf__min_samples_leaf": [20, 50, 100],
        "clf__l2_regularization": [0.0, 1.0, 5.0],
        "clf__class_weight": [None, "balanced"],
    },
}


# --------------------------------------------------------------------------
# 5. Evaluation helpers
# --------------------------------------------------------------------------
def best_f1_threshold(y_true, proba) -> float:
    """Probability cut-off that maximises F1 (chosen on validation data)."""
    prec, rec, thr = metrics.precision_recall_curve(y_true, proba)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.nanargmax(f1[:-1])]) if len(thr) else 0.5


def evaluate(y_true, proba, threshold: float) -> dict:
    """Threshold-free and threshold-based metrics for one model."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = metrics.confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    single_class = len(np.unique(y_true)) < 2
    return {
        "ROC-AUC": np.nan if single_class else metrics.roc_auc_score(y_true, proba),
        "PR-AUC": np.nan if single_class else metrics.average_precision_score(y_true, proba),
        "TPR (recall)": tp / (tp + fn) if (tp + fn) else 0.0,
        "TNR (specificity)": tn / (tn + fp) if (tn + fp) else 0.0,
        "Precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "F1": metrics.f1_score(y_true, pred, zero_division=0),
        "Balanced accuracy": metrics.balanced_accuracy_score(y_true, pred),
        "Accuracy": metrics.accuracy_score(y_true, pred),
        "Threshold": threshold,
    }


# --------------------------------------------------------------------------
# 6. One new video (used by the app's prediction page)
# --------------------------------------------------------------------------
def features_for_new_video(title: str, description: str, duration_seconds: int,
                           tags_count: int, category_id: int, topic: str,
                           language: str, weekday: str, hour: int) -> pd.DataFrame:
    """Turn the app's form inputs into the same feature columns as training."""
    raw = pd.DataFrame([{
        "title": title, "description": description,
        "duration_seconds": int(duration_seconds), "tags_count": int(tags_count),
        "category_id": int(category_id), "query": topic,
        "default_language": language, "publish_weekday": weekday,
        "publish_hour": int(hour),
    }])
    return engineer_features(raw)[FEATURES]
