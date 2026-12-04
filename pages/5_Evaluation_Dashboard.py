"""Page 5: evaluation dashboard for the tuned models on the held-out test set."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn import metrics
from sklearn.calibration import calibration_curve

from src import app_utils as au
from src import yt_pipeline as yp

st.set_page_config(page_title="Evaluation Dashboard", page_icon="📈", layout="wide")
st.title("Evaluation dashboard (held-out test set)")

models, thresholds = au.tuned_models()
data, _, (tr, va, te), _ = au.default_data()
X_test, y_test = data.loc[te, yp.FEATURES], data.loc[te, yp.TARGET]
proba = {k: m.predict_proba(X_test)[:, 1] for k, m in models.items()}
final = au.final_model_name()
table = pd.DataFrame({au.NAMES[k]: yp.evaluate(y_test, proba[k], thresholds[k]) for k in models}).T

st.markdown(f"Test set: **{len(te):,} videos from channels never seen in training**, "
            f"{y_test.mean():.0%} high-engagement. Final model (chosen on validation PR-AUC): **{au.NAMES[final]}**.")
st.caption("The tuned models are re-trained when the app starts. Scores can differ from the notebook in the "
           "second or third decimal place because the cloud server's numerical libraries differ slightly; "
           "the report quotes the notebook's results.")
r = table.loc[au.NAMES[final]]
k = st.columns(6)
k[0].metric("ROC-AUC", f"{r['ROC-AUC']:.3f}", delta=f"{r['ROC-AUC'] - 0.5:+.3f} vs chance")
k[1].metric("PR-AUC", f"{r['PR-AUC']:.3f}", delta=f"{r['PR-AUC'] - y_test.mean():+.3f} vs base rate")
k[2].metric("Precision", f"{r['Precision']:.3f}")
k[3].metric("Recall (TPR)", f"{r['TPR (recall)']:.3f}")
k[4].metric("Specificity (TNR)", f"{r['TNR (specificity)']:.3f}")
k[5].metric("F1", f"{r['F1']:.3f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Model comparison", "Threshold explorer", "Per-topic performance", "What drives predictions", "Uncertainty & tuning"])

with tab1:
    try:   # highlight the best value in each key column (needs jinja2, installed with Streamlit)
        styled = table.style.format("{:.3f}").highlight_max(
            axis=0, subset=["ROC-AUC", "PR-AUC", "F1", "Balanced accuracy"], color="#d4edda")
    except Exception:
        styled = table.round(3)
    st.dataframe(styled)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for key, p in proba.items():
        fpr, tpr, _ = metrics.roc_curve(y_test, p)
        axes[0].plot(fpr, tpr, color=au.COLORS[key], lw=2.2 if key == final else 1.2,
                     label=f"{au.NAMES[key]} ({metrics.roc_auc_score(y_test, p):.3f})")
        if key == "baseline":
            continue   # a constant score has no real PR curve: shown as the dashed base-rate line
        prec, rec, _ = metrics.precision_recall_curve(y_test, p)
        axes[1].plot(rec, prec, color=au.COLORS[key], lw=2.2 if key == final else 1.2,
                     label=f"{au.NAMES[key]} ({metrics.average_precision_score(y_test, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=.8)
    axes[0].set(title="ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].axhline(y_test.mean(), color="k", ls="--", lw=.8, label=f"Baseline = base rate ({y_test.mean():.2f})")
    axes[1].set(title="Precision-recall curves", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.legend(fontsize=8)
    au.show(fig)
    st.caption("All models use the decision threshold chosen on the validation set. PR-AUC is the main "
               "metric because only about a quarter of videos are positive.")

with tab2:
    name = st.selectbox("Model", ["rf", "hgb", "logreg"], index=["rf", "hgb", "logreg"].index(final),
                        format_func=lambda x: au.NAMES[x])
    thr = st.slider("Decision threshold", 0.05, 0.95, float(round(thresholds[name], 2)), 0.01)
    res = yp.evaluate(y_test, proba[name], thr)
    c = st.columns(4)
    c[0].metric("Precision", f"{res['Precision']:.3f}")
    c[1].metric("Recall", f"{res['TPR (recall)']:.3f}")
    c[2].metric("Specificity", f"{res['TNR (specificity)']:.3f}")
    c[3].metric("Videos flagged", int((proba[name] >= thr).sum()))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    cm = metrics.confusion_matrix(y_test, (proba[name] >= thr).astype(int))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=["Pred. normal", "Pred. high"], yticklabels=["Normal", "High"])
    axes[0].set_title("Confusion matrix")
    frac, mean_pred = calibration_curve(y_test, proba[name], n_bins=8, strategy="quantile")
    axes[1].plot(mean_pred, frac, marker="o", color=au.COLORS[name])
    axes[1].plot([0, 1], [0, 1], "k--", lw=.8)
    axes[1].set(title="Calibration", xlabel="Predicted probability", ylabel="Observed share")
    au.show(fig)
    st.caption("A lower threshold catches more high-engagement videos (recall) but flags more false alarms (precision). "
               "Which trade-off is right depends on the cost of reviewing an upload versus missing one.")

with tab3:
    rows = []
    for topic, g in data.loc[te].groupby("topic"):
        yy = y_test.loc[g.index]
        pp = pd.Series(proba[final], index=te).loc[g.index]
        rows.append({"topic": topic, "videos": len(g), "positives": int(yy.sum()),
                     "ROC-AUC": metrics.roc_auc_score(yy, pp) if yy.nunique() > 1 else np.nan,
                     "PR-AUC": metrics.average_precision_score(yy, pp) if yy.nunique() > 1 else np.nan})
    tp = pd.DataFrame(rows).set_index("topic").sort_values("ROC-AUC")
    c1, c2 = st.columns([2, 3])
    c1.dataframe(tp.round(3))
    fig, ax = plt.subplots(figsize=(7, 3.8))
    tp["ROC-AUC"].plot.barh(ax=ax, color="#55A868")
    ax.axvline(r["ROC-AUC"], color="k", ls="--", lw=1, label="overall")
    ax.axvline(0.5, color="grey", ls=":", lw=1, label="chance")
    ax.set_xlim(0.3, 1); ax.legend(); ax.set_ylabel("")
    with c2:
        au.show(fig)
    st.caption("Small topics have wide uncertainty. A topic far below the overall line means the model serves those creators less well.")

with tab4:
    imp = au.load_csv("permutation_importance.csv")
    if imp is not None:
        top = imp.head(15)[::-1]
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh(top.index, top.iloc[:, 0], xerr=top.iloc[:, 1], color="#55A868")
        ax.set_title(f"Permutation importance of the final model (test set, from the notebook)")
        ax.set_xlabel("drop in PR-AUC when the feature is shuffled")
        au.show(fig)
    lift = au.load_csv("lift.csv")
    if lift is not None:
        st.markdown("**Lift: how much better than chance are the top-ranked uploads?**")
        st.dataframe(lift.round(2))

with tab5:
    ci = au.load_csv("bootstrap_ci.csv")
    if ci is not None:
        st.markdown("**95% confidence intervals (1,000 channel-level bootstrap resamples of the test set)**")
        st.dataframe(ci)
    tuning = au.load_csv("tuning_summary.csv")
    if tuning is not None:
        st.markdown("**Grid search with grouped 5-fold cross-validation (training set)**")
        st.dataframe(tuning)
    for f in ["fig08_tuning_curves.png", "fig12_feature_importance.png"]:
        path = au.FIG_DIR / f
        if path.exists():
            st.image(str(path))
