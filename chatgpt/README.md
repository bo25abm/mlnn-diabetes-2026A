# Diabetes cleaning and model comparison

## Files

- `clean_and_explore.py`: detects the workbook header, normalizes and cleans values, writes the clean CSV and cleaning log, and creates exploratory figures.
- `train_and_evaluate.py`: compares Random Forest and XGBoost with fold-local iterative imputation, Optuna tuning, OOF threshold selection, test metrics, and model diagnostics.
- `requirements.txt`: exact package versions used for the tested environment.

## Run order

Use Python 3.11–3.13. Put the scripts and source `.xlsx` workbook in one directory.

```bash
python -m pip install -r requirements.txt
python clean_and_explore.py your_workbook.xlsx
python train_and_evaluate.py
```

The cleaning script writes `diabetes_clean.csv`, `cleaning_log.csv`, and `eda/`.
The modeling script reads `diabetes_clean.csv` and writes `model_results/` with
`per_run_metrics.csv`, `mean_sd_summary.csv`, `test_predictions.csv`, and figures.

For a short end-to-end smoke test:

```bash
python train_and_evaluate.py --quick
```

`--quick` uses one 75/25 split, two Optuna trials per model, and two-fold CV.
It checks the workflow, not model quality or full-experiment reproducibility.

## Modeling choices

- Each estimator is one scikit-learn `Pipeline`: `IterativeImputer(add_indicator=True)`
  followed by the classifier. The imputer is therefore refit inside each CV fold.
- Optuna uses a seeded TPE sampler. Average precision is the tuning objective
  because it focuses on the precision–recall trade-off under class imbalance.
- Random Forest uses `class_weight="balanced_subsample"`. XGBoost uses
  `scale_pos_weight = negatives / positives`, calculated from that run's training
  partition only.
- The operating threshold is selected from out-of-fold training probabilities:
  the highest threshold that still achieves at least 0.80 recall. It is then
  held fixed for the test set. The script also reports the default 0.50 threshold.
- No imputation is written back to `diabetes_clean.csv`.

## Runtime

Full mode performs 10 stratified train/test runs. For every run and model it
executes 40 Optuna trials with 5-fold CV, plus OOF prediction and diagnostics.
Runtime depends on CPU and library builds; the 15-minute target is an aim, not
a guarantee. Use `--quick` first to validate the local environment.
