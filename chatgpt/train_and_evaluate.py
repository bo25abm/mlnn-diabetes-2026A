#!/usr/bin/env python3
"""Compare leakage-safe Random Forest and XGBoost diabetes classifiers.

Run in the folder containing diabetes_clean.csv:
    python train_and_evaluate.py
    python train_and_evaluate.py --quick

Full mode: 2 train/test fractions x 5 seeds x 2 models; 40 Optuna trials
per model/run with stratified 5-fold CV. This is computationally substantial.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score, cross_val_predict,
    learning_curve,
)
from sklearn.metrics import (
    roc_auc_score, average_precision_score, recall_score, precision_score,
    f1_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, roc_curve, precision_recall_curve,
)
from sklearn.calibration import calibration_curve
from sklearn.base import clone
import optuna
from xgboost import XGBClassifier
import shap

warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEEDS = [11, 23, 37, 51, 79]
FRACTIONS = [0.25, 0.50]  # test fractions: 75/25 and 50/50


def make_preprocessor(seed: int) -> IterativeImputer:
    # IterativeImputer is inside every Pipeline, so each CV fold fits its own
    # imputer using only that fold's training partition. add_indicator preserves
    # explicit missingness signals for the downstream classifier.
    return IterativeImputer(
        max_iter=5, tol=1e-3, initial_strategy="median",
        add_indicator=True, random_state=seed, skip_complete=True,
    )


def make_pipeline(model_name: str, params: dict, seed: int, scale_pos_weight: float) -> Pipeline:
    if model_name == "Random Forest":
        clf = RandomForestClassifier(
            **params, random_state=seed, n_jobs=-1,
            class_weight="balanced_subsample", oob_score=False,
        )
    else:
        clf = XGBClassifier(
            **params, random_state=seed, n_jobs=1, tree_method="hist",
            eval_metric="logloss", scale_pos_weight=scale_pos_weight,
            verbosity=0,
        )
    return Pipeline([("imputer", make_preprocessor(seed)), ("classifier", clf)])


def metric_row(y_true, probabilities, threshold: float) -> dict:
    pred = (probabilities >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(y_true, probabilities),
        "recall": recall_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "brier_score": brier_score_loss(y_true, probabilities),
    }


def choose_recall_threshold(y, oof_prob, target_recall=0.80) -> float:
    # Pick the highest threshold whose OOF recall meets the screening target.
    # This maximizes the operating threshold (and usually precision) subject
    # to sensitivity >= 0.80, rather than choosing a threshold on test data.
    candidates = np.unique(np.r_[0.0, oof_prob, 1.0])
    eligible = []
    for threshold in candidates:
        if recall_score(y, (oof_prob >= threshold).astype(int), zero_division=0) >= target_recall:
            eligible.append(float(threshold))
    return max(eligible) if eligible else 0.0


def tune_model(name, X, y, seed, trials, folds, scale_pos_weight):
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)

    def objective(trial):
        if name == "Random Forest":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 120, 320, step=40),
                "max_depth": trial.suggest_int("max_depth", 3, 18),
                "min_samples_split": trial.suggest_int("min_samples_split", 2, 18),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
                "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.6, 0.8]),
                "max_samples": trial.suggest_float("max_samples", 0.65, 1.0),
            }
        else:
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 420, step=40),
                "max_depth": trial.suggest_int("max_depth", 2, 6),
                "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.15, log=True),
                "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
                "min_child_weight": trial.suggest_float("min_child_weight", 1, 12),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 12, log=True),
                "gamma": trial.suggest_float("gamma", 0, 3),
            }
        pipe = make_pipeline(name, params, seed, scale_pos_weight)
        # Average precision is the tuning objective: it summarizes precision-
        # recall trade-offs and is more informative than accuracy under class
        # imbalance. Recall >= 0.80 is then enforced separately via OOF threshold.
        scores = cross_val_score(
            pipe, X, y, cv=cv, scoring="average_precision", n_jobs=1,
            error_score="raise",
        )
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=trials, show_progress_bar=False)
    return study.best_params, study.best_value


def plot_confusion(y, pred, title, path):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.8, 4.8), constrained_layout=True)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["No diabetes", "Diabetes"],
                yticklabels=["No diabetes", "Diabetes"])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title(title, pad=12)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_curves(predictions, outdir, fraction_label):
    # Combine repeated test predictions to give stable pooled diagnostic curves.
    fig, ax = plt.subplots(figsize=(6.4, 4.8), constrained_layout=True)
    for model in ["Random Forest", "XGBoost"]:
        sub = predictions[(predictions.model == model) & (predictions.fraction == fraction_label)]
        if len(sub):
            fpr, tpr, _ = roc_curve(sub.y_true, sub.probability)
            ax.plot(fpr, tpr, label=f"{model} (AUC {roc_auc_score(sub.y_true, sub.probability):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate",
           title=f"ROC curves — {fraction_label} test")
    ax.legend()
    fig.savefig(outdir / f"roc_{fraction_label.replace('/', '-')}.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.8), constrained_layout=True)
    for model in ["Random Forest", "XGBoost"]:
        sub = predictions[(predictions.model == model) & (predictions.fraction == fraction_label)]
        if len(sub):
            precision, recall, _ = precision_recall_curve(sub.y_true, sub.probability)
            ap = average_precision_score(sub.y_true, sub.probability)
            ax.plot(recall, precision, label=f"{model} (AP {ap:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title=f"Precision–recall curves — {fraction_label} test")
    ax.legend()
    fig.savefig(outdir / f"pr_{fraction_label.replace('/', '-')}.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 4.8), constrained_layout=True)
    for model in ["Random Forest", "XGBoost"]:
        sub = predictions[(predictions.model == model) & (predictions.fraction == fraction_label)]
        if len(sub):
            frac_pos, mean_pred = calibration_curve(sub.y_true, sub.probability, n_bins=8, strategy="quantile")
            ax.plot(mean_pred, frac_pos, marker="o", label=model)
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1, label="Perfect calibration")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed diabetes frequency",
           title=f"Calibration — {fraction_label} test")
    ax.legend()
    fig.savefig(outdir / f"calibration_{fraction_label.replace('/', '-')}.png", bbox_inches="tight")
    plt.close(fig)


def diagnostics_for_representative(name, best_pipeline, X_train, y_train, X_test, y_test,
                                   seed, outdir, quick):
    """Generate per-model diagnostics on one representative fitted run."""
    model_slug = "random_forest" if name == "Random Forest" else "xgboost"
    fitted = clone(best_pipeline).fit(X_train, y_train)
    Xt = fitted.named_steps["imputer"].transform(X_train)
    Xv = fitted.named_steps["imputer"].transform(X_test)
    clf = fitted.named_steps["classifier"]

    # SHAP beeswarm on a bounded, deterministic sample to keep CPU runtime sane.
    feature_names = list(X_train.columns) + [
        f"{c}_missing" for c, flag in zip(X_train.columns, fitted.named_steps["imputer"].indicator_.features_)
    ]
    # IterativeImputer appends indicators only for columns missing during fit.
    feature_names = feature_names[:Xt.shape[1]]
    sample_n = min(180 if not quick else 60, len(Xt))
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(len(Xt), sample_n, replace=False)
    try:
        explainer = shap.TreeExplainer(clf)
        values = explainer.shap_values(Xt[sample_idx])
        if isinstance(values, list):
            values = values[-1]
        if getattr(values, "ndim", 2) == 3:
            values = values[:, :, -1]
        exp = shap.Explanation(values=values, data=Xt[sample_idx], feature_names=feature_names)
        plt.figure(figsize=(7.0, 5.2))
        shap.plots.beeswarm(exp, max_display=12, show=False)
        plt.title(f"SHAP feature impact — {name}")
        plt.tight_layout()
        plt.savefig(outdir / f"shap_{model_slug}.png", dpi=220, bbox_inches="tight")
        plt.close()
    except Exception as exc:
        (outdir / f"shap_{model_slug}_NOT_GENERATED.txt").write_text(str(exc))

    if name == "Random Forest":
        # OOB error diagnostic: fit imputer on training data only, then grow a
        # warm-start forest and record 1 - OOB accuracy as trees are added.
        oob_errors, tree_counts = [], []
        for n_trees in ([40, 80, 120] if quick else [50, 100, 150, 200, 250, 300]):
            rf = RandomForestClassifier(
                n_estimators=n_trees, max_depth=clf.max_depth,
                min_samples_split=clf.min_samples_split, min_samples_leaf=clf.min_samples_leaf,
                max_features=clf.max_features, max_samples=clf.max_samples,
                class_weight="balanced_subsample", bootstrap=True, oob_score=True,
                n_jobs=-1, random_state=seed,
            ).fit(Xt, y_train)
            tree_counts.append(n_trees)
            oob_errors.append(1 - rf.oob_score_)
        fig, ax = plt.subplots(figsize=(6.4, 4.5), constrained_layout=True)
        ax.plot(tree_counts, oob_errors, marker="o")
        ax.set(xlabel="Number of trees", ylabel="OOB error (1 − accuracy)",
               title="Random Forest out-of-bag error")
        fig.savefig(outdir / "rf_oob_error.png", bbox_inches="tight")
        plt.close(fig)
    else:
        # Separate diagnostic fit to expose train/validation log-loss by boosting
        # round. The production/tuned estimator remains in a leakage-safe Pipeline.
        from sklearn.model_selection import train_test_split as split
        X_a, X_b, y_a, y_b = split(Xt, y_train, test_size=0.2, stratify=y_train, random_state=seed)
        diag_params = clf.get_params()
        diag_params.update({"n_estimators": 500 if not quick else 120, "early_stopping_rounds": 25,
                            "eval_metric": "logloss", "n_jobs": 1})
        diag = XGBClassifier(**diag_params)
        diag.fit(X_a, y_a, eval_set=[(X_a, y_a), (X_b, y_b)], verbose=False)
        results = diag.evals_result()
        fig, ax = plt.subplots(figsize=(6.4, 4.5), constrained_layout=True)
        ax.plot(results["validation_0"]["logloss"], label="Training")
        ax.plot(results["validation_1"]["logloss"], label="Validation")
        ax.set(xlabel="Boosting round", ylabel="Log loss",
               title="XGBoost train vs validation log-loss")
        ax.legend()
        fig.savefig(outdir / "xgb_logloss.png", bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="tiny end-to-end smoke test")
    parser.add_argument("--input", default="diabetes_clean.csv", help="cleaned CSV path")
    parser.add_argument("--output-dir", default="model_results", help="output folder")
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    outdir = Path(args.output_dir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    eda_dir = outdir / "figures"
    eda_dir.mkdir(exist_ok=True)

    df = pd.read_csv(input_path)
    if "outcome" not in df:
        raise ValueError("Input CSV must contain an 'outcome' column.")
    df = df.dropna(subset=["outcome"]).copy()
    y = df.pop("outcome").astype(int).to_numpy()
    X = df.apply(pd.to_numeric, errors="coerce")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Outcome must contain both binary classes 0 and 1.")

    if args.quick:
        seeds, fractions, trials, folds = [11], [0.25], 2, 2
        print("QUICK MODE: one split, two trials/model, two-fold CV.", flush=True)
    else:
        seeds, fractions, trials, folds = SEEDS, FRACTIONS, 40, 5
        print("FULL MODE: 10 split runs; 40 Optuna trials/model/run; 5-fold CV.", flush=True)

    all_metrics, all_predictions = [], []
    representative = {}
    started = time.time()
    run_count = len(seeds) * len(fractions)
    run_i = 0

    for test_fraction in fractions:
        fraction_label = "75/25" if test_fraction == 0.25 else "50/50"
        for seed in seeds:
            run_i += 1
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_fraction, stratify=y, random_state=seed
            )
            ratio = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
            cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            print(f"\n[{run_i}/{run_count}] split={fraction_label}, seed={seed}, "
                  f"train={len(y_train)}, test={len(y_test)}", flush=True)

            for model_name in ["Random Forest", "XGBoost"]:
                print(f"  Tuning {model_name}: {trials} Optuna trials...", flush=True)
                best_params, best_cv_ap = tune_model(
                    model_name, X_train, y_train, seed, trials, folds, ratio
                )
                best_pipe = make_pipeline(model_name, best_params, seed, ratio)
                print(f"  Best CV average precision={best_cv_ap:.4f}; generating OOF probabilities...", flush=True)
                oof_prob = cross_val_predict(
                    best_pipe, X_train, y_train, cv=cv, method="predict_proba",
                    n_jobs=1,
                )[:, 1]
                threshold = choose_recall_threshold(y_train, oof_prob, 0.80)

                fitted = clone(best_pipe).fit(X_train, y_train)
                test_prob = fitted.predict_proba(X_test)[:, 1]
                m05 = metric_row(y_test, test_prob, 0.5)
                mtuned = metric_row(y_test, test_prob, threshold)
                for threshold_name, threshold_value, metrics in [
                    ("0.5", 0.5, m05), ("recall_target_0.80", threshold, mtuned)
                ]:
                    all_metrics.append({
                        "model": model_name, "fraction": fraction_label, "seed": seed,
                        "threshold_type": threshold_name, "threshold": threshold_value,
                        "best_cv_average_precision": best_cv_ap, **metrics,
                    })
                for truth, probability in zip(y_test, test_prob):
                    all_predictions.append({
                        "model": model_name, "fraction": fraction_label, "seed": seed,
                        "y_true": int(truth), "probability": float(probability),
                    })
                representative[(model_name, fraction_label)] = (
                    best_pipe, X_train.copy(), y_train.copy(), X_test.copy(), y_test.copy(), seed
                )
                print(f"  {model_name}: threshold={threshold:.3f}, "
                      f"test recall={mtuned['recall']:.3f}, ROC-AUC={mtuned['roc_auc']:.3f}", flush=True)

    metrics_df = pd.DataFrame(all_metrics)
    predictions_df = pd.DataFrame(all_predictions)
    metrics_path = outdir / "per_run_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    summary = metrics_df.groupby(["model", "fraction", "threshold_type"]).agg(
        runs=("seed", "count"),
        threshold_mean=("threshold", "mean"), threshold_sd=("threshold", "std"),
        **{f"{m}_mean": (m, "mean") for m in
           ["roc_auc", "average_precision", "recall", "precision", "f1", "balanced_accuracy", "brier_score"]},
        **{f"{m}_sd": (m, "std") for m in
           ["roc_auc", "average_precision", "recall", "precision", "f1", "balanced_accuracy", "brier_score"]},
    ).reset_index()
    summary_path = outdir / "mean_sd_summary.csv"
    summary.to_csv(summary_path, index=False)
    predictions_df.to_csv(outdir / "test_predictions.csv", index=False)

    # Per-fraction aggregate confusion matrices, ROC, PR, and calibration curves.
    for fraction_label in sorted(predictions_df.fraction.unique()):
        save_curves(predictions_df, eda_dir, fraction_label)
        for model_name in ["Random Forest", "XGBoost"]:
            rows = metrics_df[(metrics_df.model == model_name) &
                              (metrics_df.fraction == fraction_label) &
                              (metrics_df.threshold_type == "recall_target_0.80")]
            pred = predictions_df[(predictions_df.model == model_name) &
                                  (predictions_df.fraction == fraction_label)]
            # Each run's own OOF-selected threshold is used for its test predictions.
            tuned_pred = []
            for _, r in pred.iterrows():
                row = rows[rows.seed == r.seed]
                tuned_pred.append(int(r.probability >= float(row.threshold.iloc[0])))
            plot_confusion(pred.y_true.to_numpy(), np.array(tuned_pred),
                           f"{model_name} — {fraction_label}, OOF recall-target threshold",
                           eda_dir / f"confusion_{model_name.lower().replace(' ', '_')}_{fraction_label.replace('/', '-')}.png")

    # Learning curves on one fixed stratified split per fraction and model.
    # Training sizes span 20%-80%; validation remains the held-out test partition.
    for fraction_label in sorted({k[1] for k in representative}):
        for model_name in ["Random Forest", "XGBoost"]:
            pipe, Xtr, ytr, Xte, yte, seed = representative[(model_name, fraction_label)]
            sizes = [0.2, 0.35, 0.5, 0.65, 0.8]
            scores = []
            for frac in sizes:
                n = max(20, int(len(ytr) * frac))
                sub_idx, _ = train_test_split(
                    np.arange(len(ytr)), train_size=n, stratify=ytr, random_state=seed
                )
                fitted = clone(pipe).fit(Xtr.iloc[sub_idx], ytr[sub_idx])
                scores.append(roc_auc_score(yte, fitted.predict_proba(Xte)[:, 1]))
            fig, ax = plt.subplots(figsize=(6.4, 4.5), constrained_layout=True)
            ax.plot(np.array(sizes) * 100, scores, marker="o")
            ax.set(xlabel="Training-set size (% of training partition)",
                   ylabel="Held-out test ROC-AUC",
                   title=f"Learning curve — {model_name}, {fraction_label}")
            fig.savefig(eda_dir / f"learning_curve_{model_name.lower().replace(' ', '_')}_{fraction_label.replace('/', '-')}.png",
                        bbox_inches="tight")
            plt.close(fig)

    # Representative model diagnostics for the 75/25 split, or the only quick run.
    for model_name in ["Random Forest", "XGBoost"]:
        key = (model_name, "75/25" if "75/25" in {k[1] for k in representative} else next(iter(fractions)) and ("75/25" if fractions[0] == 0.25 else "50/50"))
        pipe, Xtr, ytr, Xte, yte, seed = representative[key]
        print(f"\nGenerating diagnostics for {model_name}...", flush=True)
        diagnostics_for_representative(model_name, pipe, Xtr, ytr, Xte, yte, seed, eda_dir, args.quick)

    print("\n=== Finished ===")
    print(f"Per-run metrics: {metrics_path}")
    print(f"Mean ± SD summary: {summary_path}")
    print(f"Figures: {eda_dir}")
    print(f"Elapsed: {(time.time()-started)/60:.1f} minutes")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
