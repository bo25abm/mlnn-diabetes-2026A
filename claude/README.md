# Diabetes: cleaning, EDA, and Random Forest vs XGBoost

## Run order
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python clean_and_explore.py                  # 1. needs the .xlsx in the current folder
                                             #    -> diabetes_clean.csv, cleaning_log.csv, eda/
python train_and_evaluate.py --quick         # 2. ~1 min smoke test -> results_quick/
python train_and_evaluate.py                 # 3. full run (~5-10 min on a 4+ core laptop)
                                             #    -> results/
```
Run step 2 first: it checks that xgboost, optuna and shap work together on your machine
before you spend minutes on the full run. `--n-jobs N` limits the cores used (default: all).

## What the full run produces (`results/`)
| file | content |
|---|---|
| `per_run_metrics.csv` | one row per model x split x seed x threshold rule (0.5 and recall>=0.80), incl. confusion counts, chosen threshold, CV score, tuned parameters |
| `summary_mean_sd.csv` | the same, aggregated as "mean ± sd" text per model x split x threshold rule |
| `summary_mean_sd_numeric.csv` | numeric `*_mean` / `*_sd` columns |
| `test_predictions.csv` | every test-set probability (for your own plots) |
| `learning_curve.csv` | test ROC-AUC by training-set size |
| `figures/` | 15 PNGs: confusion matrices (x4), ROC (x2), PR (x2), calibration (x2), XGBoost log-loss with early stopping, RF OOB error, SHAP beeswarms (x2), learning curve |

## Method in brief
* One `Pipeline` per model: `IterativeImputer(add_indicator=True)` -> classifier; imputation is refit in every CV fold and on the full training part. Nothing is imputed in `diabetes_clean.csv`.
* Splits 75/25 and 50/50, stratified, seeds 0-4; identical splits for both models.
* Optuna TPE (seeded), 40 trials, 5-fold stratified CV on the training part only; objective = average precision (reasoning in the `tune()` docstring).
* Imbalance: RF `class_weight="balanced_subsample"`; XGBoost `scale_pos_weight` (tuned multiplier around neg/pos).
* Threshold: highest OOF precision among thresholds with OOF recall >= 0.80 on the training part, frozen, then applied to the test part. Test recall can land a bit above or below 0.80.

## Caveats worth knowing
* Class re-weighting shifts predicted probabilities upward, so the calibration curves and Brier scores reflect that; ranking metrics (AUC, AP) are not affected.
* The learning curve reuses hyper-parameters tuned on the seed-0 75/25 training part (no re-tuning per size), so absolute values are very slightly optimistic; compare shapes.
* The XGBoost log-loss figure is a diagnostic fit on the seed-0 75/25 training part (80/20 inner split); the final models use the tuned number of rounds, not early stopping.
* SHAP: XGBoost values are log-odds (booster `pred_contribs`), RF values are probability units, so their x-axes differ.
