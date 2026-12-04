"""Unit tests for the shared pipeline. Run with: python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import yt_pipeline as yp  # noqa: E402


def make_row(**overrides):
    row = {
        "video_id": "a", "query": "gaming", "title": "Great video!", "description": "hello",
        "channel_title": "Chan", "published_at": "2026-05-01 10:00:00+00:00", "category_id": 20,
        "default_language": "en-US", "view_count": 5000, "like_count": 100, "comment_count": 10,
        "duration_seconds": 300, "tags_count": 5, "thumbnail_url": "x", "title_length": 12,
        "description_length": 5, "title_word_count": 2, "description_word_count": 1,
        "title_uppercase_ratio": 0.08, "has_question_mark": 0, "has_exclamation": 1, "has_number": 0,
        "emoji_count": 1, "publish_year": 2026, "publish_month": 5, "publish_day": 1, "publish_hour": 10,
        "publish_weekday": "Friday", "like_view_ratio": 0.02, "comment_view_ratio": 0.002,
        "trending_score": 1.0, "title_sentiment": 0.5,
    }
    row.update(overrides)
    return row


@pytest.fixture(scope="module")
def real():
    raw = yp.load_raw(ROOT / "data" / "youtube_video_metadata.csv")
    data, log = yp.prepare(raw)
    tr, va, te = yp.split_by_channel(data)
    data = yp.add_target(data, yp.fit_topic_thresholds(data.loc[tr]))
    return raw, data, log, (tr, va, te)


def test_cleaning_removes_invalid_records():
    rows = [
        make_row(video_id="ok", title="t1"),
        make_row(video_id="reupload", title="t1"),                      # same title/channel/duration
        make_row(video_id="hidden_views", view_count=0, like_count=50, title="t2"),
        make_row(video_id="live", duration_seconds=0, title="t3"),
        make_row(video_id="few_views", view_count=500, like_count=5, title="t4"),
        make_row(video_id="hidden_likes", like_count=0, title="t5"),
        make_row(video_id="newest", published_at="2026-05-10 10:00:00+00:00", title="t6"),
    ]
    cleaned, log = yp.clean(pd.DataFrame(rows))
    assert list(cleaned["video_id"]) == ["ok"]
    assert [s["rows_removed"] for s in log] == [0, 1, 1, 1, 1, 1, 1]   # each rule removed its row
    assert "emoji_count" not in cleaned.columns           # faulty column dropped
    assert np.isclose(cleaned["engagement_rate"].iloc[0], 110 / 5000)
    assert [s["step"] for s in log] == yp.CLEANING_RULES


def test_rules_can_be_switched_off():
    df = pd.DataFrame([make_row(), make_row(video_id="b", view_count=0, like_count=3, title="x")])
    cleaned, _ = yp.clean(df, rules=[r for r in yp.CLEANING_RULES if r != "Hidden view counts"],
                          min_age_days=0, min_views=0)
    assert len(cleaned) == 2
    assert cleaned["engagement_rate"].isna().sum() == 1     # no division by zero


def test_emoji_and_punctuation_are_counted_separately():
    assert yp.count_emoji("Best goals 🔥🔥 ⚽") == 3
    assert yp.count_emoji("No emoji here!") == 0
    assert yp.count_punct("Top 10 | Highlights - Part 2!") == 3
    assert yp.count_punct("Fire 🔥") == 0


def test_feature_engineering_for_a_new_video():
    row = yp.features_for_new_video("WOW!! New Update?", "Link: https://a.com #tech #shorts", 45, 0,
                                    28, "technology", "en", "Monday", 18)
    assert list(row.columns) == yp.FEATURES
    r = row.iloc[0]
    assert r["is_short"] == 1 and r["has_tags"] == 0 and r["has_shorts_tag"] == 1
    assert r["has_question_mark"] == 1 and r["has_exclamation"] == 1
    assert r["desc_url_count"] == 1 and r["desc_hashtag_count"] == 2
    assert np.isclose(r["hour_sin"] ** 2 + r["hour_cos"] ** 2, 1.0)
    assert r["category"] == "Science & Technology"


def test_no_leakage_in_features():
    banned = set(yp.LEAKAGE_COLS + yp.AGE_PROXY_COLS + ["engagement_rate", "channel_title", "video_id"])
    assert not banned & set(yp.FEATURES)


def test_real_data_cleaning(real):
    raw, data, log, _ = real
    assert len(raw) == 3951
    assert len(data) == 3357
    assert data[yp.FEATURES].isna().sum().sum() == 0
    assert (data["view_count"] >= yp.MIN_VIEWS).all() and (data["duration_seconds"] > 0).all()


def test_split_keeps_channels_apart(real):
    _, data, _, (tr, va, te) = real
    parts = [set(data.loc[idx, yp.GROUP_COL]) for idx in (tr, va, te)]
    assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])
    assert len(tr) + len(va) + len(te) == len(data)


def test_target_is_top_quarter_of_training_data(real):
    _, data, _, (tr, _, _) = real
    share = data.loc[tr, yp.TARGET].mean()
    assert 0.23 <= share <= 0.27


def test_model_pipeline_outputs_probabilities(real):
    _, data, _, (tr, va, _) = real
    model = yp.make_model("logreg", {"clf__C": 1.0}).fit(data.loc[tr, yp.FEATURES], data.loc[tr, yp.TARGET])
    p = model.predict_proba(data.loc[va, yp.FEATURES])[:, 1]
    assert ((p >= 0) & (p <= 1)).all()
    res = yp.evaluate(data.loc[va, yp.TARGET], p, yp.best_f1_threshold(data.loc[va, yp.TARGET], p))
    assert res["ROC-AUC"] > 0.55          # clearly better than chance
