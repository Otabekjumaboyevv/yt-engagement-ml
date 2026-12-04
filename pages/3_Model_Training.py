"""Page 3: train a model with your own hyperparameters."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn import metrics
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score

from src import app_utils as au
from src import yt_pipeline as yp

st.set_page_config(page_title="Model Training", page_icon="🤖", layout="wide")
st.title("Train a model")
st.markdown(
    "Pick an algorithm and its hyperparameters. The model is trained on the **training split** "
    "and scored on the **validation split** (channels never seen in training). The controls start "
    "at the values found by the notebook's grid search. The test set is kept for the Evaluation Dashboard."
)

data, _, (tr, va, te), _ = au.current_data()
X, y = data[yp.FEATURES], data[yp.TARGET]
if data.loc[tr, yp.TARGET].nunique() < 2 or data.loc[va, yp.TARGET].nunique() < 2:
    st.error("The current preprocessing settings leave only one class. Change them on the Preprocessing page.")
    st.stop()

name = st.selectbox("Algorithm", ["logreg", "rf", "hgb", "baseline"], format_func=lambda k: au.NAMES[k],
                    index=["logreg", "rf", "hgb"].index(au.final_model_name()))
best = au.tuned_params(name)


def opt(options, key, default):
    value = best.get(key, default)
    return options.index(value) if value in options else options.index(default)


params = {}
c1, c2, c3 = st.columns(3)
if name == "logreg":
    params["clf__C"] = c1.select_slider("C (inverse regularisation strength)",
                                        [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], value=best.get("clf__C", 1.0))
    params["clf__l1_ratio"] = c2.select_slider("l1_ratio (0 = L2 ridge, 1 = L1 lasso)", [0.0, 0.25, 0.5, 0.75, 1.0],
                                               value=best.get("clf__l1_ratio", 0.0))
    params["clf__class_weight"] = c3.selectbox("class_weight", [None, "balanced"],
                                               index=opt([None, "balanced"], "clf__class_weight", None))
    st.caption("Logistic Regression: additive effects on the log-odds; inputs are standardised first.")
elif name == "rf":
    params["clf__n_estimators"] = c1.slider("n_estimators (trees)", 50, 600, 300, step=50)
    depth = c2.select_slider("max_depth", ["4", "8", "12", "16", "24", "None"],
                             value=str(best.get("clf__max_depth", "None")))
    params["clf__max_depth"] = None if depth == "None" else int(depth)
    params["clf__min_samples_leaf"] = c3.slider("min_samples_leaf", 1, 50, int(best.get("clf__min_samples_leaf", 1)))
    c4, c5 = st.columns(2)
    mf = c4.selectbox("max_features", ["log2", "sqrt", "0.3", "0.5", "1.0"],
                      index=["log2", "sqrt", "0.3", "0.5", "1.0"].index(str(best.get("clf__max_features", "sqrt"))))
    params["clf__max_features"] = mf if mf in ("log2", "sqrt") else float(mf)
    params["clf__class_weight"] = c5.selectbox("class_weight", [None, "balanced"],
                                               index=opt([None, "balanced"], "clf__class_weight", None))
    st.caption("Random Forest: averages many decorrelated trees (bagging), so it captures interactions with low variance.")
elif name == "hgb":
    params["clf__learning_rate"] = c1.select_slider("learning_rate", [0.01, 0.03, 0.05, 0.1, 0.2, 0.3],
                                                    value=best.get("clf__learning_rate", 0.1))
    params["clf__max_iter"] = c2.slider("max_iter (boosting rounds)", 50, 600, 300, step=50)
    params["clf__max_leaf_nodes"] = c3.select_slider("max_leaf_nodes", [7, 15, 31, 63],
                                                     value=int(best.get("clf__max_leaf_nodes", 31)))
    c4, c5, c6 = st.columns(3)
    params["clf__min_samples_leaf"] = c4.slider("min_samples_leaf", 5, 200, int(best.get("clf__min_samples_leaf", 20)), step=5)
    params["clf__l2_regularization"] = c5.select_slider("l2_regularization", [0.0, 0.1, 1.0, 5.0, 10.0],
                                                        value=float(best.get("clf__l2_regularization", 0.0)))
    params["clf__class_weight"] = c6.selectbox("class_weight", [None, "balanced"],
                                               index=opt([None, "balanced"], "clf__class_weight", None))
    st.caption("Gradient Boosting: adds small trees one by one, each correcting the last; the learning rate and leaf size control overfitting.")
else:
    st.caption("The baseline always predicts the training base rate. Every useful model must beat it.")

run_cv = st.checkbox("Also run 5-fold grouped cross-validation on the training split (slower)")

if st.button("Train model", type="primary"):
    model = yp.make_model(name, params or None)
    start = time.time()
    model.fit(X.loc[tr], y.loc[tr])
    secs = time.time() - start
    proba = model.predict_proba(X.loc[va])[:, 1]
    thr = yp.best_f1_threshold(y.loc[va], proba)
    res = yp.evaluate(y.loc[va], proba, thr)
    st.session_state["trained"] = {"model": model, "name": name, "threshold": thr, "params": params}

    st.success(f"Trained {au.NAMES[name]} on {len(tr):,} videos in {secs:.1f} s.")
    m = st.columns(5)
    m[0].metric("Validation ROC-AUC", f"{res['ROC-AUC']:.3f}")
    m[1].metric("Validation PR-AUC", f"{res['PR-AUC']:.3f}", help=f"Base rate = {y.loc[va].mean():.3f}")
    m[2].metric("F1", f"{res['F1']:.3f}")
    m[3].metric("Precision", f"{res['Precision']:.3f}")
    m[4].metric("Recall (TPR)", f"{res['TPR (recall)']:.3f}")
    train_auc = metrics.roc_auc_score(y.loc[tr], model.predict_proba(X.loc[tr])[:, 1])
    st.caption(f"Training ROC-AUC = {train_auc:.3f}. A large gap to validation means overfitting. "
               f"Decision threshold chosen on validation to maximise F1: {thr:.2f}.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fpr, tpr, _ = metrics.roc_curve(y.loc[va], proba)
    axes[0].plot(fpr, tpr, color=au.COLORS[name], label=f"AUC {res['ROC-AUC']:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=.8)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (validation)")
    axes[0].legend()
    cm = metrics.confusion_matrix(y.loc[va], (proba >= thr).astype(int))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[1],
                xticklabels=["Pred. normal", "Pred. high"], yticklabels=["Normal", "High"])
    axes[1].set_title("Confusion matrix (validation)")
    au.show(fig)

    if run_cv:
        with st.spinner("Cross-validating..."):
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=yp.RANDOM_STATE)
            scores = cross_val_score(yp.make_model(name, params or None), X.loc[tr], y.loc[tr],
                                     groups=data.loc[tr, yp.GROUP_COL], cv=cv, scoring="average_precision")
        st.info(f"Grouped 5-fold CV PR-AUC: {scores.mean():.3f} ± {scores.std():.3f} "
                f"(folds: {', '.join(f'{s:.3f}' for s in scores)})")
    st.markdown("This model is now available on the **Predict a Video** page.")

with st.expander("Grid-search results from the notebook"):
    tuning = au.load_csv("tuning_summary.csv")
    if tuning is not None:
        st.dataframe(tuning)
    fig_path = au.FIG_DIR / "fig08_tuning_curves.png"
    if fig_path.exists():
        st.image(str(fig_path))
