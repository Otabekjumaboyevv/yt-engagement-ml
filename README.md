# Predicting High-Engagement YouTube Videos from Upload-Time Information

Coursework 1 for **6COSC017C Machine Learning and Data Analytics** (student ID 00017859).

Can we tell, **before a video is published**, whether it will engage its audience? A video is
*high-engagement* when its engagement rate, (likes + comments) ÷ views, is in the **top 25% of
videos on the same topic**. Only information a creator controls at upload time is used as input:
title, description, duration, tags, category, language and upload time.

**Live app:** https://yt-engagement-17859.streamlit.app  
**Repository:** https://github.com/Otabekjumaboyevv/yt-engagement-ml

## Results (held-out test set: 672 videos from channels never seen in training)

| Model | ROC-AUC | PR-AUC | Recall | Specificity | Precision | F1 |
|---|---|---|---|---|---|---|
| Baseline (base rate) | 0.500 | 0.220 | 1.000 | 0.000 | 0.220 | 0.361 |
| Logistic Regression | 0.660 | 0.341 | 0.709 | 0.525 | 0.297 | 0.418 |
| **Random Forest (final)** | **0.797** | **0.567** | **0.831** | **0.609** | **0.375** | **0.517** |
| Gradient Boosting | 0.725 | 0.456 | 0.736 | 0.580 | 0.331 | 0.457 |

* Random Forest was chosen on **validation** PR-AUC, before the test set was used. Its test ROC-AUC
  95% confidence interval (channel-level bootstrap) is 0.72–0.86.
* Among the 10% of uploads it ranks highest, **69% are high-engagement**, 3.1× the base rate.
* The most important inputs are duration, number of tags, title capitalisation, category and topic.

## Repository structure

```
├── data/youtube_video_metadata.csv      # dataset (Nawani, 2026, CC BY 4.0), unchanged
├── notebooks/MLDA_CW1_YouTube_Engagement.ipynb   # full analysis: EDA → preparation → models → evaluation
├── src/yt_pipeline.py                   # cleaning, features, split, target, models (shared by app + tests)
├── src/app_utils.py                     # cached helpers for the Streamlit pages
├── streamlit_app.py                     # app home page
├── pages/                               # app pages: exploration, preprocessing, training, prediction, dashboard
├── artifacts/                           # tuned hyperparameters and result tables written by the notebook
├── figures/                             # figures written by the notebook (used in the report)
├── tests/test_pipeline.py               # unit tests (pytest)
├── requirements.txt                     # dependencies with exact versions
├── Dockerfile                           # full containerisation of the app
└── LICENSE                              # MIT licence (code); the dataset keeps its CC BY 4.0 licence
```

## Setup

Requires **Python 3.12 or newer**.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. Install the exact dependencies
pip install -r requirements.txt

# 3. (Optional) record the fully resolved environment as a lock file
pip freeze > requirements-lock.txt
```

## Run the notebook

Open `notebooks/MLDA_CW1_YouTube_Engagement.ipynb` in VS Code (Python + Jupyter extensions) or
Jupyter, choose the `.venv` interpreter as the kernel, and **Run All**. The full run takes about
5 minutes, most of it the grid search. It rewrites `artifacts/` and `figures/`, which the app reads.

## Run the app

```bash
streamlit run streamlit_app.py
```

Pages: **Data Exploration**, **Preprocessing** (switch cleaning rules on and off), **Model Training**
(choose an algorithm and hyperparameters), **Predict a Video** (inference with what-if analysis) and
**Evaluation Dashboard** (test metrics, curves, threshold explorer, per-topic results, feature importance).

## Run the tests

```bash
python -m pytest -q
```

The notebook also ends with a reproducibility test. It checks that `src/yt_pipeline.py` produces
exactly the same cleaned data, split, labels and predictions as the notebook.

## Docker

```bash
docker build -t yt-engagement .
docker run -p 8501:8501 yt-engagement      # then open http://localhost:8501
```

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. At [share.streamlit.io](https://share.streamlit.io), choose **Create app**, then select the
   repository, branch `main` and main file `streamlit_app.py`.
3. Under **Advanced settings**, choose **Python 3.12**, then **Deploy**.

## Data and licence

Nawani, T. (2026) *YouTube Video Metadata*. Mendeley Data, V1. doi:10.17632/4gf2nhbr9d.1.
Licensed under CC BY 4.0. The data was collected with the YouTube Data API v3. The code in this
repository is released under the MIT licence.
