#!/usr/bin/env python3
"""
Clean and explore a messy diabetes outcomes workbook.

Run from the directory containing the .xlsx file:
    python clean_and_explore.py
Or specify a workbook:
    python clean_and_explore.py path/to/file.xlsx

Outputs:
    diabetes_clean.csv
    cleaning_log.csv
    eda/*.png

Dependencies: pandas, numpy, openpyxl, matplotlib, seaborn, scikit-learn
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif


# Clinical plausibility bounds are intentionally broad screening limits, not
# diagnostic/reference ranges. Values outside them are treated as impossible
# for a living adult in this general-purpose dataset and set to NaN:
#
# pregnancies: 0..30 (count; higher values are not biologically credible here)
# glucose_mg_dl: 20..600 (blood glucose concentration; excludes non-physiologic values)
# blood_pressure_mmhg: 20..250 (diastolic pressure; excludes near-zero/extreme values)
# skin_thickness_mm: 1..100 (adult skinfold thickness; zero is handled as unmeasured)
# insulin_mu_u_ml: 1..3000 (serum insulin; broad upper plausibility bound)
# bmi_kg_m2: 10..100 (adult BMI; outside this range is not credible for this cohort)
# diabetes_pedigree_func: 0..10 (dimensionless score; broad nonnegative bound)
# age_years: 18..120 (adult-only cohort; excludes under-18 and beyond human lifespan)
#
# Zero is a valid value for pregnancies and pedigree function. In this common
# diabetes dataset, zero for glucose, blood pressure, skin thickness, insulin,
# and BMI is used as a sentinel for "not measured", so those zeros become NaN.
PLAUSIBILITY = {
    "pregnancies": (0, 30),
    "glucose": (20, 600),
    "blood_pressure": (20, 250),
    "skin_thickness": (1, 100),
    "insulin": (1, 3000),
    "bmi": (10, 100),
    "diabetes_pedigree_func": (0, 10),
    "age": (18, 120),
}
ZERO_IS_MISSING = {
    "glucose", "blood_pressure", "skin_thickness",
    "insulin", "bmi",
}

LOG_KINDS = [
    "unit_or_text_suffix_removed", "decimal_comma_converted",
    "quotes_removed", "text_zero_converted", "missing_token_to_nan",
    "numeric_parse_failed", "outcome_label_normalized",
    "implausible_value_to_nan", "zero_sentinel_to_nan",
    "duplicate_rows_removed",
]


def snake_case_header(value: object) -> str:
    """Normalize a header and remove parenthesized/bracketed units."""
    s = str(value).strip().lower()
    s = re.sub(r"\([^)]*(?:mg|mm|kg|mu|ml|year|mmhg)[^)]*\)", "", s, flags=re.I)
    s = re.sub(r"\[[^\]]*\]", "", s)
    s = s.replace("/", " ")
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    aliases = {
        "glucose_level": "glucose",
        "glucose": "glucose",
        "blood_pressure": "blood_pressure",
        "skin_thickness": "skin_thickness",
        "insulin": "insulin",
        "bmi": "bmi",
        "diabetes_pedigree_func": "diabetes_pedigree_func",
        "age": "age",
        "outcome_target": "outcome",
        "outcome": "outcome",
        "pregnancies": "pregnancies",
    }
    return aliases.get(s, s)


def detect_header(raw: pd.DataFrame) -> int:
    """Find the row most resembling the expected diabetes dataset header."""
    expected = {"pregnancies", "glucose", "blood", "skin", "insulin", "bmi", "age", "outcome"}
    best_idx, best_score = None, -1
    for i in range(min(len(raw), 50)):
        vals = [str(x).strip().lower() for x in raw.iloc[i].dropna().tolist()]
        joined = " ".join(vals)
        score = sum(token in joined for token in expected)
        if score > best_score:
            best_idx, best_score = i, score
    if best_idx is None or best_score < 5:
        raise ValueError("Could not confidently detect the header row in the first 50 rows.")
    return int(best_idx)


def parse_number(value: object) -> tuple[float, set[str]]:
    """Parse numeric values while recording transformations."""
    fixes: set[str] = set()
    if pd.isna(value):
        return np.nan, {"missing_token_to_nan"}
    s = str(value).strip()
    if not s or s.lower() in {"?", "missing", "na", "n/a", "null", "none", "-", "--", "unknown"}:
        return np.nan, {"missing_token_to_nan"}

    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        s = s[1:-1].strip()
        fixes.add("quotes_removed")

    if s.lower() in {"zero", "nil", "none"}:
        fixes.add("text_zero_converted")
        return 0.0, fixes

    # Convert decimal commas when a comma is between digits and no decimal dot exists.
    if re.fullmatch(r"[+-]?\d+,\d+", s):
        s = s.replace(",", ".")
        fixes.add("decimal_comma_converted")
    elif re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")

    # Keep the first numeric token; suffixes such as units are discarded.
    match = re.search(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s)
    if not match:
        return np.nan, fixes | {"numeric_parse_failed"}
    token = match.group(0)
    if s[match.end():].strip() or s[:match.start()].strip():
        fixes.add("unit_or_text_suffix_removed")
    try:
        return float(token), fixes
    except ValueError:
        return np.nan, fixes | {"numeric_parse_failed"}


def normalize_outcome(value: object) -> tuple[float, set[str]]:
    """Map common positive/negative outcome spellings to 1/0."""
    if pd.isna(value):
        return np.nan, {"missing_token_to_nan"}
    original = str(value).strip()
    if (original.startswith('"') and original.endswith('"')) or (original.startswith("'") and original.endswith("'")):
        original = original[1:-1].strip()
        fixes = {"quotes_removed"}
    else:
        fixes = set()
    key = re.sub(r"[^a-z0-9]+", "", original.lower())
    positive = {"1", "yes", "y", "true", "positive", "pos", "diabetic", "diabetes", "present"}
    negative = {"0", "no", "n", "false", "negative", "neg", "non diabetic", "nondiabetic", "absent"}
    if key in positive:
        result = 1.0
    elif key in negative:
        result = 0.0
    else:
        result, extra = parse_number(original)
        fixes |= extra
        if result not in (0.0, 1.0):
            result = np.nan
    if pd.notna(result):
        fixes.add("outcome_label_normalized")
    return result, fixes


def load_workbook(path: Path) -> tuple[pd.DataFrame, int]:
    book = pd.ExcelFile(path)
    # Select the sheet with the strongest header match.
    best = None
    for sheet in book.sheet_names:
        raw = pd.read_excel(path, sheet_name=sheet, header=None, dtype=object)
        try:
            row = detect_header(raw)
            if best is None or row < best[2]:
                best = (raw, sheet, row)
        except ValueError:
            continue
    if best is None:
        raise ValueError("No worksheet contains a recognizable header row.")
    raw, sheet, header_row = best
    headers = [snake_case_header(v) for v in raw.iloc[header_row].tolist()]
    data = raw.iloc[header_row + 1:].copy()
    data.columns = headers
    data = data.dropna(how="all").reset_index(drop=True)
    # Make duplicate/blank headers safe without silently overwriting columns.
    seen = {}
    fixed = []
    for col in data.columns:
        base = col or "unnamed"
        n = seen.get(base, 0)
        seen[base] = n + 1
        fixed.append(base if n == 0 else f"{base}_{n+2}")
    data.columns = fixed
    return data, header_row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", nargs="?", help="Excel workbook; defaults to the first .xlsx in this folder")
    args = parser.parse_args()
    folder = Path.cwd()
    if args.workbook:
        workbook = Path(args.workbook).expanduser().resolve()
    else:
        candidates = sorted(p for p in folder.glob("*.xlsx") if not p.name.startswith("~$"))
        if not candidates:
            raise FileNotFoundError("No .xlsx workbook found in the current folder.")
        workbook = candidates[0]

    data, header_row = load_workbook(workbook)
    rows_before = len(data)
    logs = {col: {kind: 0 for kind in LOG_KINDS} for col in data.columns}

    if "outcome" not in data.columns:
        candidates = [c for c in data.columns if "outcome" in c or "target" in c]
        if candidates:
            data = data.rename(columns={candidates[0]: "outcome"})
        else:
            raise ValueError(f"Outcome column not found. Detected columns: {list(data.columns)}")

    # Normalize every column before removing duplicates.
    for col in data.columns:
        converted = []
        for value in data[col]:
            if col == "outcome":
                number, fixes = normalize_outcome(value)
                # Count this only when the source value actually changes
                # (e.g. "Positive" -> 1); numeric 0/1 are already normalized.
                try:
                    original_numeric = float(str(value).strip().strip("\\\"'"))
                except (TypeError, ValueError):
                    original_numeric = np.nan
                if pd.notna(number) and (pd.isna(original_numeric) or number != original_numeric):
                    fixes.add("outcome_label_normalized")
                else:
                    fixes.discard("outcome_label_normalized")
            else:
                number, fixes = parse_number(value)
            converted.append(number)
            for kind in fixes:
                if kind in logs[col]:
                    logs[col][kind] += 1
        data[col] = converted

    # Handle known sentinel zeros BEFORE plausibility screening so they are
    # logged as "not measured", not as physically implausible measurements.
    for col in ZERO_IS_MISSING:
        if col in data.columns:
            zeros = data[col].eq(0)
            logs[col]["zero_sentinel_to_nan"] += int(zeros.sum())
            data.loc[zeros, col] = np.nan

    # Plausibility screening follows sentinel handling. Bounds are documented
    # above and are deliberately broad adult-cohort screening assumptions.
    for col, (low, high) in PLAUSIBILITY.items():
        if col not in data.columns:
            continue
        invalid = data[col].notna() & ~data[col].between(low, high)
        logs[col]["implausible_value_to_nan"] += int(invalid.sum())
        data.loc[invalid, col] = np.nan

    # Outcome is a binary label, not a clinical measurement.
    if "outcome" in data.columns:
        bad_outcome = data["outcome"].notna() & ~data["outcome"].isin([0.0, 1.0])
        logs["outcome"]["numeric_parse_failed"] += int(bad_outcome.sum())
        data.loc[bad_outcome, "outcome"] = np.nan

    before_dedup = len(data)
    duplicate_mask = data.duplicated(keep="first")
    duplicates_removed = int(duplicate_mask.sum())
    # Attribute exact duplicate removals to a dedicated log entry for each column.
    # Duplicate count is a dataset-level event, recorded once (not repeated
    # under every feature). The reserved column name makes this explicit.
    logs["__dataset__"] = {kind: 0 for kind in LOG_KINDS}
    logs["__dataset__"]["duplicate_rows_removed"] = duplicates_removed
    data = data.loc[~duplicate_mask].reset_index(drop=True)

    # Output files are written alongside the workbook.
    out_dir = workbook.parent
    clean_path = out_dir / "diabetes_clean.csv"
    log_path = out_dir / "cleaning_log.csv"
    data.to_csv(clean_path, index=False)
    log_rows = []
    for col, counts in logs.items():
        for kind, count in counts.items():
            log_rows.append({"column": col, "fix_kind": kind, "count": int(count)})
    pd.DataFrame(log_rows).to_csv(log_path, index=False)

    # EDA uses only rows with a known outcome for class-stratified summaries.
    eda_dir = out_dir / "eda"
    eda_dir.mkdir(exist_ok=True)
    # Remove figures from a previous run so the folder reflects this run only.
    for old_figure in eda_dir.glob("*.png"):
        old_figure.unlink()
    sns.set_theme(style="whitegrid", context="talk", font_scale=0.9)
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 15, "axes.labelsize": 13,
                         "xtick.labelsize": 10, "ytick.labelsize": 10,
                         "figure.dpi": 160, "savefig.dpi": 220})
    class_names = {0.0: "No diabetes", 1.0: "Diabetes"}
    plot_data = data[data["outcome"].isin([0.0, 1.0])].copy()
    counts = plot_data["outcome"].value_counts().reindex([0.0, 1.0], fill_value=0)
    total_labeled = int(counts.sum())

    # Class balance with both counts and percentages.
    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    bars = ax.bar([class_names[k] for k in counts.index], counts.values)
    ax.set_title("Diabetes outcome class balance")
    ax.set_ylabel("Patients (count)")
    for bar, count in zip(bars, counts.values):
        pct = 100 * count / total_labeled if total_labeled else 0
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f"{count:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=11)
    fig.savefig(eda_dir / "01_class_balance.png", bbox_inches="tight")
    plt.close(fig)

    features = [c for c in data.columns if c != "outcome" and pd.api.types.is_numeric_dtype(data[c])]
    # Per-feature distributions split by class; individual files remain legible
    # at half-page width and axis labels include measurement units.
    unit_labels = {
        "pregnancies": "Pregnancies (count)", "glucose": "Glucose (mg/dL)",
        "blood_pressure": "Diastolic blood pressure (mmHg)",
        "skin_thickness": "Skin thickness (mm)", "insulin": "Insulin (µU/mL)",
        "bmi": "BMI (kg/m²)", "diabetes_pedigree_func": "Diabetes pedigree function (unitless)",
        "age": "Age (years)",
    }
    for i, feature in enumerate(features, start=1):
        fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
        class_palette = sns.color_palette(n_colors=2)
        for class_index, cls in enumerate([0.0, 1.0]):
            vals = plot_data.loc[plot_data["outcome"] == cls, feature].dropna()
            if len(vals):
                if feature == "pregnancies":
                    # Discrete integer count: show one grouped bar per count.
                    freq = vals.round().astype(int).value_counts(normalize=True)
                    xvals = np.arange(0, int(plot_data[feature].max()) + 1)
                    heights = [float(freq.get(x, 0.0)) for x in xvals]
                    ax.bar(xvals + (class_index - 0.5) * 0.36, heights,
                           width=0.36, color=class_palette[class_index],
                           label=class_names[cls], alpha=0.9)
                    ax.set_xticks(xvals)
                else:
                    sns.histplot(vals, stat="density", element="step", fill=False,
                                 color=class_palette[class_index], linewidth=1.8,
                                 label=class_names[cls], ax=ax)
        ax.set_title(f"{unit_labels.get(feature, feature)} by diabetes outcome")
        ax.set_xlabel(unit_labels.get(feature, feature))
        ax.set_ylabel("Density")
        ax.legend(title="Outcome", fontsize=9)
        fig.savefig(eda_dir / f"02_distribution_{i:02d}_{feature}.png", bbox_inches="tight")
        plt.close(fig)

    # Spearman correlation is selected because clinical variables are often
    # skewed and contain outliers; rank correlation captures monotonic
    # association without assuming linear relationships or normality.
    corr_cols = features + (["outcome"] if "outcome" in data.columns else [])
    corr = data[corr_cols].corr(method="spearman")
    readable_names = {c: unit_labels.get(c, c.replace("_", " ").title()) for c in corr_cols}
    corr = corr.rename(index=readable_names, columns=readable_names)
    fig, ax = plt.subplots(figsize=(7.0, 5.8), constrained_layout=True)
    sns.heatmap(corr, cmap="vlag", center=0, vmin=-1, vmax=1, annot=True,
                fmt=".2f", square=True, linewidths=0.5, cbar_kws={"label": "Spearman ρ"}, ax=ax)
    ax.set_title("Spearman rank correlation")
    fig.savefig(eda_dir / "03_spearman_correlation.png", bbox_inches="tight")
    plt.close(fig)

    # Missingness by outcome class.
    miss = plot_data.groupby("outcome")[features].apply(lambda frame: frame.isna().mean() * 100).T
    miss = miss.rename(columns=class_names)
    fig, ax = plt.subplots(figsize=(7.0, 4.8), constrained_layout=True)
    miss.plot(kind="bar", ax=ax, width=0.8)
    ax.set_title("Missing values by diabetes outcome")
    ax.set_ylabel("Missing values (%)")
    ax.set_xlabel("Feature")
    ax.set_xticklabels([unit_labels.get(x, x) for x in miss.index], rotation=35, ha="right")
    ax.legend(title="Outcome")
    fig.savefig(eda_dir / "04_missingness_by_class.png", bbox_inches="tight")
    plt.close(fig)

    # Mutual information with binary outcome; median fill is used only in this
    # descriptive MI calculation (not written to the cleaned dataset and not
    # intended as model-pipeline imputation).
    mi_frame = plot_data[features].copy()
    for col in features:
        mi_frame[col] = mi_frame[col].fillna(mi_frame[col].median())
    y = plot_data["outcome"].astype(int)
    if len(y) and y.nunique() == 2 and features:
        mi_values = mutual_info_classif(mi_frame, y, discrete_features=False, random_state=42)
        mi = pd.Series(mi_values, index=features).sort_values(ascending=True)
    else:
        mi = pd.Series(dtype=float)
    fig, ax = plt.subplots(figsize=(6.8, 4.6), constrained_layout=True)
    if len(mi):
        mi.index = [unit_labels.get(x, x.replace("_", " ").title()) for x in mi.index]
        mi.plot(kind="barh", ax=ax)
    ax.set_title("Mutual information with diabetes outcome")
    ax.set_xlabel("Mutual information (nats)")
    ax.set_ylabel("Feature")
    fig.savefig(eda_dir / "05_mutual_information.png", bbox_inches="tight")
    plt.close(fig)

    # Missingness table and concise terminal summary.
    missing_pct = data.isna().mean() * 100
    print("\n=== Cleaning and EDA summary ===")
    print(f"Workbook: {workbook.name} | worksheet header row: {header_row + 1}")
    print(f"Rows before cleaning: {rows_before:,}")
    print(f"Rows after cleaning:  {len(data):,}")
    print(f"Exact duplicates removed after normalization: {duplicates_removed:,}")
    print("\nMissing values by column:")
    for col, pct in missing_pct.items():
        print(f"  {col}: {pct:.1f}%")
    if total_labeled:
        print("\nClass ratio (labeled rows):")
        for cls in [0.0, 1.0]:
            count = int(counts.loc[cls])
            print(f"  {class_names[cls]}: {count:,} ({100*count/total_labeled:.1f}%)")
    print(f"\nSaved cleaned data: {clean_path}")
    print(f"Saved cleaning log:  {log_path}")
    print(f"Saved EDA figures:   {eda_dir}")
    print("\nNote: no values were imputed in diabetes_clean.csv.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
