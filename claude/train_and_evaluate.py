#!/usr/bin/env python3
"""
train_and_evaluate.py -- Random Forest vs XGBoost on diabetes_clean.csv

    python train_and_evaluate.py            # full run (aim: < ~15 min on a laptop CPU)
    python train_and_evaluate.py --quick    # tiny end-to-end smoke test (~1 min)

Reads  : diabetes_clean.csv   (produced by clean_and_explore.py; NaN = missing)
Writes : results/  (results_quick/ with --quick)
           per_run_metrics.csv        one row per model x split x seed x threshold rule
           summary_mean_sd.csv        "mean ± sd" text table by model x split x threshold rule
           summary_mean_sd_numeric.csv  same, numeric mean/sd columns
           test_predictions.csv       every test-set probability, for your own analysis
           learning_curve.csv
           figures/*.png

Protocol (identical for both models)
  * One sklearn Pipeline per model: IterativeImputer(add_indicator=True) -> classifier.
    Imputation is therefore re-fitted on the training portion of every CV fold, and on
    the full training part for the final fit; the test part never influences it.
    (Pipeline(memory=...) only *caches* identical fits, e.g. the same fold re-used by
    different Optuna trials; it does not change what is fitted on what.)
  * Splits: 75/25 and 50/50, stratified, 5 seeds each. The split for a given
    (fraction, seed) is generated once and shared by both models.
  * Tuning: Optuna TPE (seeded), N_TRIALS trials per model per run, stratified 5-fold CV
    on that run's TRAINING part only.
  * Threshold: chosen from out-of-fold training predictions (see choose_threshold), then
    frozen and applied to the test part. 0.5-threshold results are reported as well.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (must precede import)
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import calibration_curve
from sklearn.model_selection import (StratifiedKFold, cross_val_predict, cross_val_score,
                                     train_test_split)
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)

try:
    import optuna
    import shap
    import xgboost as xgb
except ImportError as e:  # pragma: no cover
    sys.exit(f"Missing package ({e.name}). Install with:  pip install -r requirements.txt")

# ------------------------------------------------------------------ settings
TARGET = "outcome"
CLASS_NAMES = {0: "No diabetes", 1: "Diabetes"}
MODEL_LABEL = {"rf": "Random Forest", "xgb": "XGBoost"}
MODEL_COLOR = {"rf": "#009E73", "xgb": "#CC79A7"}
SPLITS = {"75_25": 0.25, "50_50": 0.50}           # name -> test_size
SPLIT_LABEL = {"75_25": "75/25 split", "50_50": "50/50 split"}
TARGET_RECALL = 0.80

FULL = dict(seeds=[0, 1, 2, 3, 4], n_trials=40, cv_folds=5,
            rf_trees=(100, 300), xgb_rounds=(50, 400),
            lc_fracs=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
            shap_rows=200, oob_max_trees=500, oob_step=10,
            es_max_rounds=1000, es_patience=30, subsample_rows=None, out="results")
QUICK = dict(seeds=[0, 1], n_trials=4, cv_folds=3,
             rf_trees=(20, 60), xgb_rounds=(20, 60),
             lc_fracs=[0.3, 0.6],
             shap_rows=40, oob_max_trees=60, oob_step=10,
             es_max_rounds=100, es_patience=5, subsample_rows=300, out="results_quick")


def log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------- pipelines
def make_imputer(seed):
    # BayesianRidge round-robin imputation of each incomplete column from the others.
    # add_indicator=True appends a 0/1 "was missing" column for every feature that had
    # missing values when the imputer was fitted -- missingness itself can be
    # informative here (insulin/skin thickness are missing far more than other columns).
    # min_value=0 stops regression imputation from producing negative glucose/insulin etc.
    return IterativeImputer(estimator=BayesianRidge(), max_iter=10, initial_strategy="median",
                            min_value=0.0, add_indicator=True, random_state=seed)


def make_classifier(model, p, seed, pos_ratio):
    if model == "rf":
        return RandomForestClassifier(
            n_estimators=p["n_estimators"], max_depth=p["max_depth"],
            min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
            max_samples=p["max_samples"], bootstrap=True,
            # Imbalance for RF: class weights recomputed inside each bootstrap sample, so
            # every tree sees a balanced loss even though bootstrap draws vary.
            class_weight="balanced_subsample", n_jobs=1, random_state=seed)
    return xgb.XGBClassifier(
        n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
        max_depth=p["max_depth"], min_child_weight=p["min_child_weight"],
        subsample=p["subsample"], colsample_bytree=p["colsample_bytree"],
        reg_lambda=p["reg_lambda"],
        # Imbalance for XGBoost: gradient re-weighting of the positive class via
        # scale_pos_weight (= negatives/positives of this training part, times a tuned
        # multiplier). Class_weight does not exist for XGB; sample weights are equivalent.
        scale_pos_weight=pos_ratio * p["spw_mult"],
        tree_method="hist", eval_metric="logloss", n_jobs=1, random_state=seed, verbosity=0)


def make_pipeline(model, params, seed, pos_ratio, memory=None):
    return Pipeline([("imputer", make_imputer(seed)),
                     ("clf", make_classifier(model, params, seed, pos_ratio))],
                    memory=memory)


def suggest_params(model, trial, cfg):
    if model == "rf":
        return dict(
            n_estimators=trial.suggest_int("n_estimators", *cfg["rf_trees"]),
            max_depth=trial.suggest_int("max_depth", 3, 14),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 12),
            max_features=trial.suggest_float("max_features", 0.2, 1.0),
            max_samples=trial.suggest_float("max_samples", 0.5, 1.0))
    return dict(
        n_estimators=trial.suggest_int("n_estimators", *cfg["xgb_rounds"]),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        max_depth=trial.suggest_int("max_depth", 2, 6),
        min_child_weight=trial.suggest_float("min_child_weight", 1.0, 10.0, log=True),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        spw_mult=trial.suggest_float("spw_mult", 0.5, 1.5))


# ------------------------------------------------------------------ tuning
def tune(model, Xtr, ytr, seed, cfg, n_jobs, cache_dir):
    """Optuna/TPE search; objective = mean average precision over stratified CV folds.

    Why average precision (area under the precision-recall curve)?
      Diabetes screening is a recall-first problem: we will end up operating at a
      threshold that keeps recall >= 0.80, so what matters is how much precision
      (= how few false alarms / unnecessary follow-ups) we keep in the high-recall
      region of the curve. AP summarises exactly that, it is threshold-free (so the
      threshold can be fixed afterwards on out-of-fold predictions), it focuses on the
      positive class and so is not inflated by the ~65 % negatives the way accuracy or
      ROC-AUC can be, and it is rank-based, so it is unaffected by the probability
      distortion that class re-weighting introduces. Optimising recall or F1 directly
      would be tuning to one threshold that we then throw away.
    """
    pos_ratio = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    cv = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=seed)

    def objective(trial):
        params = suggest_params(model, trial, cfg)
        pipe = make_pipeline(model, params, seed, pos_ratio, memory=cache_dir)
        scores = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="average_precision",
                                 n_jobs=n_jobs, error_score="raise")
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=cfg["n_trials"], show_progress_bar=False)
    return study.best_params, float(study.best_value), pos_ratio, cv


def choose_threshold(y, p, target_recall=TARGET_RECALL):
    """Threshold from OUT-OF-FOLD training predictions.

    Among all thresholds whose OOF recall is >= target, take the one with the highest
    OOF precision (ties -> the higher threshold). Falls back to the lowest-recall
    shortfall (largest recall) if the target is unreachable. The threshold is then
    frozen; the model refit on the whole training part is a little stronger than the
    fold models, so test recall can land slightly above or below the target.
    """
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]               # align with thr
    ok = np.where(rec >= target_recall)[0]
    if len(ok) == 0:
        return float(thr[np.argmax(rec)])
    best = ok[prec[ok] == prec[ok].max()][-1]
    return float(thr[best])


def metrics_at(y, p, thr):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return dict(threshold=float(thr),
                roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                recall=recall_score(y, yhat, zero_division=0),
                precision=precision_score(y, yhat, zero_division=0),
                f1=f1_score(y, yhat, zero_division=0),
                balanced_accuracy=balanced_accuracy_score(y, yhat),
                brier=brier_score_loss(y, p), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


# ----------------------------------------------------------------- one run
def run_one(model, split, seed, split_idx, X, y, cfg, n_jobs, tmp_root):
    tr, te = split_idx
    Xtr, ytr, Xte, yte = X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]
    cache = tempfile.mkdtemp(dir=tmp_root)       # imputation cache; deleted below
    try:
        params, cv_ap, pos_ratio, cv = tune(model, Xtr.to_numpy(float), ytr.to_numpy(int),
                                            seed, cfg, n_jobs, cache)
        pipe = make_pipeline(model, params, seed, pos_ratio, memory=cache)
        oof = cross_val_predict(pipe, Xtr.to_numpy(float), ytr.to_numpy(int), cv=cv,
                                method="predict_proba", n_jobs=n_jobs)[:, 1]
        thr = choose_threshold(ytr.to_numpy(int), oof)
        oof_at = metrics_at(ytr.to_numpy(int), oof, thr)
        final = make_pipeline(model, params, seed, pos_ratio, memory=cache)
        final.fit(Xtr.to_numpy(float), ytr.to_numpy(int))
        p_te = final.predict_proba(Xte.to_numpy(float))[:, 1]
    finally:
        shutil.rmtree(cache, ignore_errors=True)

    rows = []
    for rule, t in (("0.5", 0.5), (f"recall>={TARGET_RECALL:.2f}", thr)):
        m = metrics_at(yte.to_numpy(int), p_te, t)
        rows.append(dict(model=model, split=split, seed=seed, threshold_rule=rule, **m,
                         cv_average_precision=cv_ap, oof_recall_at_threshold=oof_at["recall"],
                         oof_precision_at_threshold=oof_at["precision"],
                         n_train=len(tr), n_test=len(te), best_params=json.dumps(params)))
    art = dict(params=params, pos_ratio=pos_ratio, threshold=thr, pipe=final,
               p_te=p_te, y_te=yte.to_numpy(int), Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return rows, art


# ---------------------------------------------------------------- plotting
def style():
    plt.rcParams.update({
        "font.size": 11, "axes.labelsize": 11, "axes.titlesize": 12,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight"})


def legend_below(ax, ncol=2):
    """Legend in the margin under the axes so it never covers data."""
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=ncol, frameon=False)


def savefig(fig, figdir, name):
    fig.savefig(figdir / name)
    plt.close(fig)


def fig_confusion(rows_df, figdir):
    for model in MODEL_LABEL:
        for split in SPLITS:
            d = rows_df[(rows_df.model == model) & (rows_df.split == split)
                        & (rows_df.threshold_rule != "0.5")]
            cm = np.array([[d.tn.mean(), d.fp.mean()], [d.fn.mean(), d.tp.mean()]])
            pct = cm / cm.sum(axis=1, keepdims=True) * 100
            fig, ax = plt.subplots(figsize=(4.2, 3.8))
            ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]:.1f}\n({pct[i, j]:.0f}%)", ha="center",
                            va="center", fontsize=12, fontweight="bold",
                            color="white" if pct[i, j] > 55 else "black")
            names = [CLASS_NAMES[0], CLASS_NAMES[1]]
            ax.set_xticks([0, 1], names)
            ax.set_yticks([0, 1], names, rotation=90, va="center")
            ax.set_xlabel("Predicted class")
            ax.set_ylabel("Actual class")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0)
            savefig(fig, figdir, f"confusion_{model}_{split}.png")


def fig_roc_pr(rows_df, preds, figdir):
    grid = np.linspace(0, 1, 101)
    for split in SPLITS:
        figs = {k: plt.subplots(figsize=(4.6, 4.4)) for k in ("roc", "pr")}
        for model in MODEL_LABEL:
            curves_roc, curves_pr, aucs, aps = [], [], [], []
            for seed, (y, p) in preds[(model, split)].items():
                fpr, tpr, _ = roc_curve(y, p)
                curves_roc.append(np.interp(grid, fpr, tpr))
                pr, rc, _ = precision_recall_curve(y, p)
                curves_pr.append(np.interp(grid, rc[::-1], pr[::-1]))
                aucs.append(roc_auc_score(y, p))
                aps.append(average_precision_score(y, p))
            d = rows_df[(rows_df.model == model) & (rows_df.split == split)
                        & (rows_df.threshold_rule != "0.5")]
            for key, curves, score, lab in (("roc", curves_roc, aucs, "AUC"),
                                            ("pr", curves_pr, aps, "AP")):
                fig, ax = figs[key]
                m, s = np.mean(curves, 0), np.std(curves, 0, ddof=1)
                ax.plot(grid, m, color=MODEL_COLOR[model], lw=2,
                        label=f"{MODEL_LABEL[model]} ({lab} {np.mean(score):.3f} ± "
                              f"{np.std(score, ddof=1):.3f})")
                ax.fill_between(grid, np.clip(m - s, 0, 1), np.clip(m + s, 0, 1),
                                color=MODEL_COLOR[model], alpha=0.18, lw=0)
                if key == "roc":
                    ax.plot(d.fp.mean() / (d.fp.mean() + d.tn.mean()), d.recall.mean(), "o",
                            ms=8, mfc="white", mec=MODEL_COLOR[model], mew=2)
                else:
                    ax.plot(d.recall.mean(), d.precision.mean(), "o", ms=8, mfc="white",
                            mec=MODEL_COLOR[model], mew=2)
        prevalence = np.mean(np.concatenate([y for y, _ in preds[("rf", split)].values()]))
        fig, ax = figs["roc"]
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Chance")
        ax.plot([], [], "o", mfc="white", mec="black", mew=2, ms=8,
                label=f"Chosen threshold (train recall ≥ {TARGET_RECALL:.2f})")
        ax.set_xlabel("False-positive rate (1 − specificity)")
        ax.set_ylabel("True-positive rate (recall)")
        ax.set_aspect("equal")
        legend_below(ax, ncol=1)
        savefig(fig, figdir, f"roc_{split}.png")
        fig, ax = figs["pr"]
        ax.axhline(prevalence, ls="--", color="grey", lw=1,
                   label=f"No-skill (prevalence {prevalence:.2f})")
        ax.plot([], [], "o", mfc="white", mec="black", mew=2, ms=8,
                label=f"Chosen threshold (train recall ≥ {TARGET_RECALL:.2f})")
        ax.set_xlabel("Recall (sensitivity)")
        ax.set_ylabel("Precision (positive predictive value)")
        ax.set_ylim(0, 1.02)
        legend_below(ax, ncol=1)
        savefig(fig, figdir, f"pr_{split}.png")


def fig_calibration(preds, figdir, n_bins):
    # Note: both models are trained with class re-weighting, which pushes predicted
    # probabilities upward; expect curves BELOW the diagonal. Ranking metrics (AUC, AP)
    # are unaffected; Brier score and this plot show the distortion.
    for split in SPLITS:
        fig, ax = plt.subplots(figsize=(4.6, 4.4))
        for model in MODEL_LABEL:
            y = np.concatenate([v[0] for v in preds[(model, split)].values()])
            p = np.concatenate([v[1] for v in preds[(model, split)].values()])
            frac_pos, mean_pred = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
            ax.plot(mean_pred, frac_pos, "o-", color=MODEL_COLOR[model], lw=2, ms=6,
                    label=MODEL_LABEL[model])
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="Perfect calibration")
        ax.set_xlabel("Mean predicted probability of diabetes")
        ax.set_ylabel("Observed fraction with diabetes")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        legend_below(ax, ncol=1)
        savefig(fig, figdir, f"calibration_{split}.png")


def fit_imputed(art, seed, rows=None):
    """Fit just the imputer step of a tuned pipeline on the training part; transform."""
    imp = make_imputer(seed)
    A = imp.fit_transform(art["Xtr"].to_numpy(float))
    B = imp.transform(art["Xte"].to_numpy(float) if rows is None else rows)
    names = list(imp.get_feature_names_out(list(art["Xtr"].columns)))
    return imp, A, B, names


def fig_xgb_early_stopping(art, seed, cfg, figdir):
    """Train vs validation log-loss per boosting round, with early stopping.

    Diagnostic fit on the seed-0 75/25 TRAINING part only: it is split 80/20
    (stratified); the imputer is fitted on the 80 % and applied to the 20 %; the tuned
    hyper-parameters are kept but the number of rounds is raised and early stopping
    (patience cfg['es_patience']) picks the round count. The test part is not touched.
    """
    Xa, Xb, ya, yb = train_test_split(art["Xtr"], art["ytr"], test_size=0.2,
                                      stratify=art["ytr"], random_state=seed)
    imp = make_imputer(seed)
    A = imp.fit_transform(Xa.to_numpy(float))
    B = imp.transform(Xb.to_numpy(float))
    p = dict(art["params"])
    clf = xgb.XGBClassifier(
        n_estimators=cfg["es_max_rounds"], learning_rate=p["learning_rate"],
        max_depth=p["max_depth"], min_child_weight=p["min_child_weight"],
        subsample=p["subsample"], colsample_bytree=p["colsample_bytree"],
        reg_lambda=p["reg_lambda"], scale_pos_weight=art["pos_ratio"] * p["spw_mult"],
        tree_method="hist", eval_metric="logloss", early_stopping_rounds=cfg["es_patience"],
        n_jobs=1, random_state=seed, verbosity=0)
    clf.fit(A, ya.to_numpy(int), eval_set=[(A, ya.to_numpy(int)), (B, yb.to_numpy(int))],
            verbose=False)
    res = clf.evals_result()
    tr, va = res["validation_0"]["logloss"], res["validation_1"]["logloss"]
    best = int(clf.best_iteration)
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    ax.plot(range(1, len(tr) + 1), tr, color="#0072B2", lw=2, label="Training")
    ax.plot(range(1, len(va) + 1), va, color="#D55E00", lw=2, label="Validation")
    ax.axvline(best + 1, color="black", ls="--", lw=1.2, label=f"Early-stopping round ({best + 1})")
    ax.set_xlabel("Boosting round")
    ax.set_ylabel("Log-loss")
    legend_below(ax, ncol=3)
    savefig(fig, figdir, "xgb_logloss_early_stopping.png")


def fig_rf_oob(art, seed, cfg, figdir):
    """OOB error vs number of trees (tuned RF, fitted on the seed-0 75/25 training part)."""
    imp = make_imputer(seed)
    A = imp.fit_transform(art["Xtr"].to_numpy(float))
    y = art["ytr"].to_numpy(int)
    p = art["params"]
    rf = RandomForestClassifier(
        n_estimators=cfg["oob_step"], max_depth=p["max_depth"],
        min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
        max_samples=p["max_samples"], bootstrap=True, oob_score=True,
        class_weight="balanced_subsample", warm_start=True, n_jobs=1, random_state=seed)
    ns, errs = [], []
    for n in range(cfg["oob_step"], cfg["oob_max_trees"] + 1, cfg["oob_step"]):
        rf.set_params(n_estimators=n)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")      # few trees -> some rows have no OOB vote yet
            rf.fit(A, y)
        dec = rf.oob_decision_function_
        have = ~np.isnan(dec).any(axis=1)
        ns.append(n)
        errs.append(float(np.mean((dec[have, 1] >= 0.5) != y[have]) * 100))
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    ax.plot(ns, errs, color=MODEL_COLOR["rf"], lw=2)
    ax.axvline(p["n_estimators"], color="black", ls="--", lw=1.2,
               label=f"Tuned number of trees ({p['n_estimators']})")
    ax.set_xlabel("Number of trees")
    ax.set_ylabel("Out-of-bag error at 0.5 threshold (%)")
    legend_below(ax, ncol=1)
    savefig(fig, figdir, "rf_oob_error.png")


def fig_shap(model, art, seed, cfg, figdir):
    """SHAP beeswarm of the tuned model (seed-0, 75/25), explained on up to
    cfg['shap_rows'] test rows after imputation. RF: shap.TreeExplainer (probability of
    'Diabetes'). XGBoost: exact TreeSHAP via the booster's pred_contribs (log-odds)."""
    pipe = art["pipe"]
    Xte = art["Xte"]
    n = min(cfg["shap_rows"], len(Xte))
    Xs = Xte.iloc[:n].to_numpy(float)
    Z = pipe[:-1].transform(Xs)
    names = list(pipe[:-1].get_feature_names_out(list(Xte.columns)))
    names = [nm.replace("missingindicator_", "missing: ") for nm in names]
    clf = pipe[-1]
    if model == "xgb":
        contrib = clf.get_booster().predict(xgb.DMatrix(Z), pred_contribs=True)
        values, base = contrib[:, :-1], contrib[:, -1]
        xlabel = "SHAP value (impact on log-odds of diabetes)"
    else:
        sv = shap.TreeExplainer(clf).shap_values(Z, check_additivity=False)
        if isinstance(sv, list):                    # older shap: [class0, class1]
            sv = sv[1]
        sv = np.asarray(sv)
        values = sv[:, :, 1] if sv.ndim == 3 else sv    # newer shap: (n, features, classes)
        base = np.zeros(len(Z))
        xlabel = "SHAP value (impact on predicted probability of diabetes)"
    expl = shap.Explanation(values=values, base_values=base, data=Z, feature_names=names)
    plt.figure(figsize=(5.6, 4.6))
    shap.plots.beeswarm(expl, max_display=12, show=False, plot_size=None)
    ax = plt.gca()
    ax.set_xlabel(xlabel, fontsize=11)
    ax.tick_params(axis="both", labelsize=10)
    savefig(plt.gcf(), figdir, f"shap_beeswarm_{model}.png")


def learning_curve(arts, X, y, cfg, n_jobs):
    """Test ROC-AUC vs training-set size (20-80 % of ALL patients), 5 seeds each.

    Hyper-parameters are the ones tuned on the seed-0 75/25 training part and are NOT
    re-tuned per size (re-tuning 70 points would blow the runtime budget). The imputer
    is refitted for every point. Caveat: some rows of the evaluation sets here were
    inside the data used to choose those hyper-parameters, so absolute AUCs can be very
    slightly optimistic; read the SHAPE of the curve and the gap between models.
    """
    rows = []
    for model in MODEL_LABEL:
        a = arts[model]
        for f in cfg["lc_fracs"]:
            for seed in cfg["seeds"]:
                tr, te = train_test_split(np.arange(len(y)), train_size=f, stratify=y,
                                          random_state=seed)
                ratio = float((y.iloc[tr] == 0).sum() / (y.iloc[tr] == 1).sum())
                pipe = make_pipeline(model, a["params"], seed, ratio)
                pipe.fit(X.iloc[tr].to_numpy(float), y.iloc[tr].to_numpy(int))
                p = pipe.predict_proba(X.iloc[te].to_numpy(float))[:, 1]
                rows.append(dict(model=model, train_fraction=f, seed=seed, n_train=len(tr),
                                 n_test=len(te), roc_auc=roc_auc_score(y.iloc[te], p)))
        log(f"  learning curve done: {MODEL_LABEL[model]}")
    return pd.DataFrame(rows)


def fig_learning_curve(lc, figdir):
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    for model in MODEL_LABEL:
        d = lc[lc.model == model].groupby("train_fraction")["roc_auc"].agg(["mean", "std"])
        x = d.index.to_numpy() * 100
        ax.plot(x, d["mean"], "o-", color=MODEL_COLOR[model], lw=2, label=MODEL_LABEL[model])
        ax.fill_between(x, d["mean"] - d["std"], d["mean"] + d["std"],
                        color=MODEL_COLOR[model], alpha=0.18, lw=0)
    ax.set_xlabel("Training set size (% of all patients)")
    ax.set_ylabel("Test ROC-AUC")
    legend_below(ax, ncol=2)
    savefig(fig, figdir, "learning_curve.png")


# ----------------------------------------------------------------- summary
METRICS = ["roc_auc", "average_precision", "recall", "precision", "f1",
           "balanced_accuracy", "brier"]


def summarise(df):
    g = df.groupby(["model", "split", "threshold_rule"], sort=False)
    num = g[METRICS].agg(["mean", "std"])
    num.columns = [f"{m}_{s}".replace("_std", "_sd") for m, s in num.columns]
    num.insert(0, "n_runs", g.size())
    num = num.reset_index()
    txt = num[["model", "split", "threshold_rule", "n_runs"]].copy()
    for m in METRICS:
        txt[m] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(num[f"{m}_mean"], num[f"{m}_sd"])]
    return txt, num


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="tiny end-to-end smoke test")
    ap.add_argument("--data", default="diabetes_clean.csv")
    ap.add_argument("--n-jobs", type=int, default=-1,
                    help="parallel CV folds (default: all cores)")
    args = ap.parse_args()
    cfg = QUICK if args.quick else FULL
    os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning")   # also silences joblib workers
    out = Path(cfg["out"])
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    style()
    t0 = time.time()

    df = pd.read_csv(args.data)
    if cfg["subsample_rows"]:
        df, _ = train_test_split(df, train_size=cfg["subsample_rows"], stratify=df[TARGET],
                                 random_state=0)
        df = df.reset_index(drop=True)
    df = df[df[TARGET].notna()].reset_index(drop=True)      # a label is needed to train/score
    y = df[TARGET].astype(int)
    X = df.drop(columns=[TARGET]).astype(float)
    log(f"Data: {len(X)} patients, {X.shape[1]} features, "
        f"{y.mean() * 100:.1f}% diabetic   [{'QUICK' if args.quick else 'FULL'} mode]")

    # one split per (fraction, seed), shared by both models
    splits = {(name, seed): train_test_split(np.arange(len(y)), test_size=frac, stratify=y,
                                             random_state=seed)
              for name, frac in SPLITS.items() for seed in cfg["seeds"]}

    tmp_root = tempfile.mkdtemp(prefix="imp_cache_")
    all_rows, preds, arts = [], {}, {}
    n_total = len(MODEL_LABEL) * len(SPLITS) * len(cfg["seeds"])
    done = 0
    try:
        for split in SPLITS:
            for model in MODEL_LABEL:
                preds[(model, split)] = {}
                for seed in cfg["seeds"]:
                    t1 = time.time()
                    rows, art = run_one(model, split, seed, splits[(split, seed)], X, y, cfg,
                                        args.n_jobs, tmp_root)
                    all_rows += rows
                    preds[(model, split)][seed] = (art["y_te"], art["p_te"])
                    if split == "75_25" and seed == cfg["seeds"][0]:
                        arts[model] = art              # kept for SHAP / OOB / ES / learning curve
                    done += 1
                    r = rows[1]
                    el = time.time() - t0
                    log(f"[{done:>2}/{n_total}] {MODEL_LABEL[model]:<13} {SPLIT_LABEL[split]} "
                        f"seed {seed}: AUC {r['roc_auc']:.3f}  AP {r['average_precision']:.3f}  "
                        f"thr {r['threshold']:.3f}  recall {r['recall']:.2f}  "
                        f"prec {r['precision']:.2f}  ({time.time() - t1:.0f}s; "
                        f"elapsed {el / 60:.1f} min, ETA {(el / done) * (n_total - done) / 60:.1f} min)")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    res = pd.DataFrame(all_rows)
    res.to_csv(out / "per_run_metrics.csv", index=False)
    txt, num = summarise(res)
    txt.to_csv(out / "summary_mean_sd.csv", index=False)
    num.to_csv(out / "summary_mean_sd_numeric.csv", index=False)
    pd.DataFrame([dict(model=m, split=s, seed=sd, y_true=int(yt), proba=float(pp))
                  for (m, s), d in preds.items() for sd, (yy, p) in d.items()
                  for yt, pp in zip(yy, p)]).to_csv(out / "test_predictions.csv", index=False)

    log("\nFigures ...")
    fig_confusion(res, figdir)
    fig_roc_pr(res, preds, figdir)
    fig_calibration(preds, figdir, n_bins=5 if args.quick else 8)
    seed0 = cfg["seeds"][0]
    fig_xgb_early_stopping(arts["xgb"], seed0, cfg, figdir)
    fig_rf_oob(arts["rf"], seed0, cfg, figdir)
    for model in MODEL_LABEL:
        fig_shap(model, arts[model], seed0, cfg, figdir)
    log("Learning curve ...")
    lc = learning_curve(arts, X, y, cfg, args.n_jobs)
    lc.to_csv(out / "learning_curve.csv", index=False)
    fig_learning_curve(lc, figdir)

    pd.set_option("display.width", 200, "display.max_columns", 20)
    log("\nMean ± sd over seeds (test parts)\n" + txt.to_string(index=False))
    log(f"\nDone in {(time.time() - t0) / 60:.1f} min. Outputs in {out}/")


if __name__ == "__main__":
    main()
