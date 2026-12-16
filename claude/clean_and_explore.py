#!/usr/bin/env python3
"""
clean_and_explore.py  --  clean a messy patient-records spreadsheet and explore it.

Run it from the folder that contains the .xlsx:

    python clean_and_explore.py                 # uses the only .xlsx in the folder
    python clean_and_explore.py my_file.xlsx    # or name it explicitly

Outputs (all written to the current folder):
    diabetes_clean.csv      cleaned data, NO imputation (missing values are NaN / blank)
    cleaning_log.csv        count of every kind of fix, per column
    eda/*.png               figures sized for half-page width in a report
    eda/mutual_information.csv

Design choices worth knowing about
  * Nothing is imputed here. Any fill-in of missing values belongs inside the
    cross-validated model pipeline so the fill values are learned from training
    folds only (no leakage).
  * Cleaning order per cell:  parse text -> sentinel codes -> "0 means not
    measured" -> physical-plausibility limits.  Duplicates are removed only
    after all of that, so rows that differ only by formatting ("0,351" vs 0.351)
    are recognised as identical.
  * Rows are never dropped for bad values (only for being blank or an exact
    duplicate); a bad cell becomes NaN so the rest of the row is kept.
"""

import re
import sys
import math
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
from sklearn.feature_selection import mutual_info_classif

OUT_CLEAN = "diabetes_clean.csv"
OUT_LOG = "cleaning_log.csv"
EDA_DIR = Path("eda")
TARGET = "outcome"
CLASS_NAMES = {0: "No diabetes", 1: "Diabetes"}
CLASS_COLORS = {0: "#0072B2", 1: "#D55E00"}  # colour-blind-safe blue / vermilion

# --------------------------------------------------------------------------
# Plausibility rules, one entry per feature (matched on a word in the
# snake_case column name).
#
#   lo / hi        inclusive physical limits for a LIVING ADULT.  Anything outside
#                  becomes NaN.  The limits are deliberately generous: they catch
#                  impossible values and entry errors (-25 years, 500 years,
#                  negative pressure), NOT merely unusual patients.  Tighten them
#                  if you want outlier removal rather than impossibility removal.
#   zero_missing   True when a 0 can only mean "not measured" (a living person
#                  cannot have 0 glucose / 0 BMI ...), so 0 -> NaN.  Pregnancies
#                  is the only column where 0 is a real value.
#   integer        value must be a whole number.
# --------------------------------------------------------------------------
RULES = {
    # 0 is a genuine answer (never pregnant).  25 is far above any realistic
    # count of pregnancies and well within what is physically possible, so only
    # absurd entries get removed.  Counts must be whole numbers.
    "pregnancies": dict(lo=0, hi=25, zero_missing=False, integer=True,
                        label="Pregnancies", short="Pregnancies", unit="count"),
    # Plasma glucose, mg/dL.  Below ~10 mg/dL is the lowest value ever reported
    # in a surviving patient; 1000 mg/dL is above essentially all clinical
    # readings (and beyond what point-of-care meters display).  0 = not measured.
    "glucose": dict(lo=10, hi=1000, zero_missing=True, integer=False,
                    label="Plasma glucose", short="Glucose", unit="mg/dL"),
    # Blood pressure, mmHg.  Values (median ~72) show this is DIASTOLIC pressure.
    # Diastolic < 20 is not compatible with a measurable pulse in a living adult
    # and > 200 does not occur even in hypertensive crisis.  0 = not measured;
    # -999 style sentinels are handled separately.
    "pressure": dict(lo=20, hi=200, zero_missing=True, integer=False,
                     label="Diastolic blood pressure", short="Blood pressure",
                     unit="mmHg"),
    # Triceps skin-fold thickness, mm.  Harpenden/Lange calipers only read up to
    # ~80 mm, so a bigger value cannot be a real measurement; < 1 mm is not
    # measurable.  0 = not measured.
    "skin": dict(lo=1, hi=80, zero_missing=True, integer=False,
                 label="Skin-fold thickness", short="Skin thickness", unit="mm"),
    # 2-hour serum insulin, µU/mL.  Assay detection limit is ~0.5; extreme
    # insulin resistance / insulinoma can reach a few thousand, so 3000 caps
    # impossible entries.  0 = not measured.
    "insulin": dict(lo=0.5, hi=3000, zero_missing=True, integer=False,
                    label="2-h serum insulin", short="Insulin", unit="µU/mL"),
    # Body-mass index, kg/m².  ~8 is about the lowest in a surviving adult and
    # the heaviest person on record had a BMI of ~185, so 200 is a hard ceiling.
    # BMI = 0 is impossible -> not measured.
    "bmi": dict(lo=8, hi=200, zero_missing=True, integer=False,
                label="Body-mass index", short="BMI", unit="kg/m²"),
    # Diabetes pedigree function: a derived, unit-less genetic-risk score that is
    # strictly positive.  It has no physical upper bound, so only 0 / negative
    # values (impossible for this score, i.e. not computed) are removed.
    "pedigree": dict(lo=0, hi=None, zero_missing=True, integer=False,
                     label="Diabetes pedigree function",
                     short="Pedigree func.", unit="score"),
    # Adults only: 18 is the lower bound of "adult", 120 is just under the oldest
    # verified human lifespan (122).  Catches -25 and 500.
    "age": dict(lo=18, hi=120, zero_missing=False, integer=False,
                label="Age", short="Age", unit="years"),
}

# Values that are sentinel codes for "no data", not measurements.
SENTINELS = {-999.0, -9999.0, -99.0}

MISSING_TOKENS = {"", "?", "??", "-", "--", "n/a", "na", "n.a.", "nan", "null", "none",
                  "nil", "missing", "unknown", "unk", "not measured", "not recorded",
                  "#n/a", "#value!", "#div/0!"}

NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}

POS_WORDS = {"yes", "y", "pos", "positive", "diabetic", "diabetes"}
NEG_WORDS = {"no", "n", "neg", "negative", "non-diabetic", "nondiabetic", "healthy"}
TRUE_WORDS, FALSE_WORDS = {"true", "t"}, {"false", "f"}

QUOTES = "\"'\u201c\u201d\u2018\u2019`"
# number, optional spaces, optional unit text   e.g.  "28.1 kg/m2", "33,6", "-999"
NUM_UNIT_RE = re.compile(r"^([+-]?(?:\d[\d.,]*|[.,]\d[\d.,]*))\s*([^\d\s.,+-].*)?$")


# ------------------------------------------------------------------ helpers
def is_blank(v):
    if v is None:
        return True
    if isinstance(v, float) and math.isnan(v):
        return True
    if v is pd.NaT:
        return True
    return isinstance(v, str) and v.strip() == ""


def rule_for(col):
    tokens = col.split("_")
    for key, rule in RULES.items():
        if key in tokens:
            return rule
    return None


def snake_case(name):
    """'glucose_level (mg/dL)' -> 'glucose_level';  ' Age ' -> 'age'."""
    s = str(name)
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)        # drop (units) and [units]
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", s)      # camelCase -> camel_Case
    s = re.sub(r"[^0-9A-Za-z]+", "_", s).strip("_").lower()
    if s.startswith("outcome") or s in {"target", "label", "class"}:
        s = TARGET
    return s or "unnamed"


def normalise_number_text(txt):
    """Turn '33,6' / '1.234,5' / '1,234.5' into a float.  Returns (float, tags)."""
    tags = []
    has_dot, has_comma = "." in txt, "," in txt
    if has_dot and has_comma:                      # last separator is the decimal one
        if txt.rfind(",") > txt.rfind("."):
            txt = txt.replace(".", "").replace(",", ".")
            tags.append("decimal_comma")
        else:
            txt = txt.replace(",", "")
            tags.append("thousands_separator_removed")
    elif has_comma:
        if txt.count(",") == 1:                    # '0,351' -> 0.351  (see note below)
            txt = txt.replace(",", ".")
            tags.append("decimal_comma")
        else:                                      # '1,234,567' -> thousands separators
            txt = txt.replace(",", "")
            tags.append("thousands_separator_removed")
    elif has_dot and txt.count(".") > 1:           # '1.234.567'
        txt = txt.replace(".", "")
        tags.append("thousands_separator_removed")
    # NOTE: a lone comma is always read as a decimal comma. For this data that is
    # right (every such value is < 10 or has 1-3 decimals); '1,234' would be read
    # as 1.234, not 1234.
    return float(txt), tags


def parse_numeric(v, col):
    """Best-effort conversion of one cell to float. Returns (value, [fix tags])."""
    tags = []
    if is_blank(v):
        return np.nan, tags
    if isinstance(v, (bool, np.bool_)):
        return float(v), ["bool_to_number"]
    if isinstance(v, (int, float, np.integer, np.floating)):
        f = float(v)
        return (f, tags) if math.isfinite(f) else (np.nan, ["non_finite_to_nan"])
    if not isinstance(v, str):
        return np.nan, ["unparseable_to_nan"]          # dates etc.

    s = v.strip()
    if s != v:
        tags.append("whitespace_stripped")
    unq = s.strip(QUOTES).strip()
    if unq != s:
        tags.append("quotes_removed")
    s = unq
    low = s.lower()

    if low in MISSING_TOKENS:
        return np.nan, tags + ["missing_token_to_nan"]
    if low in NUMBER_WORDS:
        return float(NUMBER_WORDS[low]), tags + ["number_word_to_number"]

    try:                                               # plain '12', '1e3', '-0.5'
        if "," not in s:
            f = float(s)
            return (f, tags) if math.isfinite(f) else (np.nan, tags + ["non_finite_to_nan"])
    except ValueError:
        pass

    m = NUM_UNIT_RE.match(s)
    if not m:
        return np.nan, tags + ["unparseable_to_nan"]
    num_txt, unit = m.group(1), (m.group(2) or "").strip()
    try:
        f, extra = normalise_number_text(num_txt)
    except ValueError:
        return np.nan, tags + ["unparseable_to_nan"]
    tags += extra
    if unit:
        tags.append("unit_suffix_removed")
        if "mmol" in unit.lower() and rule_for(col) is RULES["glucose"]:
            f *= 18.016                                # mmol/L -> mg/dL
            tags.append("unit_converted_mmol_to_mgdl")
    return f, tags


def parse_outcome(v):
    """Map the many spellings of the target to 0 / 1 (NaN if impossible)."""
    tags = []
    if is_blank(v):
        return np.nan, tags
    if isinstance(v, (bool, np.bool_)):
        return float(v), ["boolean_to_binary"]
    if isinstance(v, (int, float, np.integer, np.floating)):
        f = float(v)
        return (f, tags) if f in (0.0, 1.0) else (np.nan, ["unmapped_outcome_to_nan"])
    s = str(v)
    if s.strip() != s:
        tags.append("whitespace_stripped")
    s2 = s.strip().strip(QUOTES).strip()
    if s2 != s.strip():
        tags.append("quotes_removed")
    low = s2.lower()
    if low in MISSING_TOKENS:
        return np.nan, tags + ["missing_token_to_nan"]
    if low in ("0", "1", "0.0", "1.0"):
        return float(low), tags + ["numeric_string_to_number"]
    if low in POS_WORDS:
        return 1.0, tags + ["label_text_to_binary"]
    if low in NEG_WORDS:
        return 0.0, tags + ["label_text_to_binary"]
    if low in TRUE_WORDS:
        return 1.0, tags + ["boolean_text_to_binary"]
    if low in FALSE_WORDS:
        return 0.0, tags + ["boolean_text_to_binary"]
    return np.nan, tags + ["unmapped_outcome_to_nan"]


def apply_rules(val, col):
    """Sentinels, 'zero = not measured', then plausibility limits. -> (val, tags)"""
    if not np.isfinite(val):
        return val, []
    rule = rule_for(col)
    if val in SENTINELS:
        return np.nan, ["sentinel_code_to_nan"]
    if rule is None:
        return val, []
    if val == 0 and rule["zero_missing"]:
        return np.nan, ["zero_not_measured_to_nan"]
    if rule["integer"] and val != round(val):
        return np.nan, ["non_integer_count_to_nan"]
    if rule["lo"] is not None and val < rule["lo"]:
        return np.nan, ["impossible_value_below_min_to_nan"]
    if rule["hi"] is not None and val > rule["hi"]:
        return np.nan, ["impossible_value_above_max_to_nan"]
    return val, []


# ----------------------------------------------------------------- loading
def locate_file(argv):
    if len(argv) > 1:
        return Path(argv[1])
    files = sorted(p for p in Path.cwd().glob("*.xlsx") if not p.name.startswith("~$"))
    if not files:
        sys.exit("No .xlsx file found in the current folder.")
    if len(files) > 1:
        sys.exit("Several .xlsx files here; pass one: python clean_and_explore.py FILE.xlsx\n  "
                 + "\n  ".join(p.name for p in files))
    return files[0]


def find_header_row(raw, max_scan=40):
    """First row that has several cells, all of them text and none numeric-looking."""
    need = max(2, int(0.5 * raw.shape[1]))
    for i in range(min(max_scan, len(raw))):
        vals = [v for v in raw.iloc[i] if not is_blank(v)]
        if len(vals) < need:
            continue
        if all(isinstance(v, str) and not NUM_UNIT_RE.match(v.strip().strip(QUOTES))
               and v.strip().lower() not in MISSING_TOKENS for v in vals):
            return i
    raise ValueError("Could not find a header row in the first %d rows." % max_scan)


def load_raw(path):
    sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=object)
    name, raw = max(sheets.items(), key=lambda kv: int(kv[1].notna().to_numpy().sum()))
    h = find_header_row(raw)
    header = list(raw.iloc[h])
    body = raw.iloc[h + 1:].copy()
    keep = [j for j, name_ in enumerate(header) if not is_blank(name_)]  # unnamed cols dropped
    body = body.iloc[:, keep]
    header = [header[j] for j in keep]
    body.columns = range(len(header))
    return name, h, header, body.reset_index(drop=True)


# ---------------------------------------------------------------- cleaning
def clean(header, body):
    log = Counter()
    examples = {}

    def note(col, tag, raw_value):
        log[(col, tag)] += 1
        examples.setdefault((col, tag), repr(raw_value))

    # --- column names
    names, seen = [], Counter()
    for h in header:
        n = snake_case(h)
        seen[n] += 1
        if seen[n] > 1:
            n = f"{n}_{seen[n]}"
        names.append(n)
        if n != h:
            note(n, "column_renamed", h)

    # --- blank rows are not records
    blank = body.apply(lambda r: all(is_blank(v) for v in r), axis=1)
    if blank.any():
        log[("(all columns)", "blank_row_removed")] += int(blank.sum())
    body = body[~blank].reset_index(drop=True)
    rows_before = len(body)

    # --- cell-by-cell conversion
    data = OrderedDict()
    unparsed = Counter()
    for j, col in enumerate(names):
        out = []
        for v in body[j]:
            if col == TARGET:
                val, tags = parse_outcome(v)
            else:
                val, tags = parse_numeric(v, col)
                val, t2 = apply_rules(val, col)
                tags += t2
            for t in tags:
                note(col, t, v)
                if t in ("unparseable_to_nan", "unmapped_outcome_to_nan"):
                    unparsed[(col, repr(v))] += 1
            out.append(val)
        data[col] = out
    df = pd.DataFrame(data)
    if TARGET in df:
        df[TARGET] = df[TARGET].astype("Int64")

    # --- exact duplicates, only now that values are normalised
    raw_dups = int(body.duplicated().sum())
    dup = df.duplicated(keep="first")
    n_dup = int(dup.sum())
    if n_dup:
        log[("(all columns)", "exact_duplicate_row_removed")] += n_dup
        examples[("(all columns)", "exact_duplicate_row_removed")] = "second and later copies of a row"
    df = df[~dup].reset_index(drop=True)

    order = {c: i for i, c in enumerate(names)}
    rows = [dict(column=c, fix=t, count=n, example_raw_value=examples.get((c, t), ""))
            for (c, t), n in log.items()]
    log_df = (pd.DataFrame(rows, columns=["column", "fix", "count", "example_raw_value"])
              .assign(_o=lambda d: d["column"].map(lambda c: order.get(c, 999)))
              .sort_values(["_o", "fix"]).drop(columns="_o").reset_index(drop=True))
    return df, log_df, dict(rows_before=rows_before, raw_dups=raw_dups, n_dup=n_dup,
                            unparsed=unparsed)


# --------------------------------------------------------------------- EDA
def style():
    plt.rcParams.update({
        "font.size": 11, "axes.labelsize": 11, "axes.titlesize": 12,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    # Figures are drawn ~4.5-5.5 in wide, so they shrink only ~30 % when placed at
    # half-page width (~3.2 in); fonts >= 10 pt stay >= ~7 pt in print.


def pretty(col, short=False):
    r = rule_for(col)
    if r:
        return r["short"] if short else r["label"]
    return col.replace("_", " ").capitalize()


def axis_label(col):
    r = rule_for(col)
    return f"{r['label']} ({r['unit']})" if r else pretty(col)


def save(fig, name):
    path = EDA_DIR / name
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_class_balance(y):
    counts = y.value_counts().reindex([0, 1]).fillna(0).astype(int)
    total = counts.sum()
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    bars = ax.bar([CLASS_NAMES[k] for k in counts.index], counts.values,
                  color=[CLASS_COLORS[k] for k in counts.index], width=0.6)
    for b, n in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, n + total * 0.01,
                f"{n}\n({100 * n / total:.1f}%)", ha="center", va="bottom", fontsize=11)
    ax.set_ylim(0, counts.max() * 1.22)
    ax.set_ylabel("Patients (count)")
    ax.set_xlabel("Outcome class")
    return save(fig, "class_balance.png")


def legend_above(ax, ncol=2):
    """Legend in the margin above the axes, so it can never cover data."""
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=ncol, frameon=False,
              handlelength=1.4, columnspacing=1.2)


def plot_distribution(df, col, y):
    vals = df[col].astype(float)
    ok = vals.notna() & y.notna()
    allv = vals[ok]
    if allv.empty:
        return None
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    # Count-like variables (whole numbers, few distinct values, e.g. pregnancies)
    # are drawn as one bar per value instead of a binned histogram.
    discrete = bool(np.allclose(allv, allv.round()) and allv.nunique() <= 25)
    if discrete:
        levels = np.arange(int(allv.min()), int(allv.max()) + 1)
        w = 0.4
        for k, off in ((0, -w / 2), (1, w / 2)):
            x = vals[ok & (y == k)]
            if len(x) == 0:
                continue
            share = x.value_counts(normalize=True).reindex(levels).fillna(0) * 100
            ax.bar(levels + off, share.to_numpy(), width=w, color=CLASS_COLORS[k],
                   label=f"{CLASS_NAMES[k]} (n={len(x)})")
        ax.set_xticks(levels[::1 if len(levels) <= 20 else 2])
        ax.set_ylabel("Share of class (%)")
    else:
        bins = np.histogram_bin_edges(allv, bins="fd")
        if len(bins) - 1 > 30 or len(bins) - 1 < 8:
            bins = np.linspace(allv.min(), allv.max(), 21)
        for k in (0, 1):
            x = vals[ok & (y == k)]
            if len(x) == 0:
                continue
            ax.hist(x, bins=bins, density=True, alpha=0.55, color=CLASS_COLORS[k],
                    label=f"{CLASS_NAMES[k]} (n={len(x)})")
            ax.hist(x, bins=bins, density=True, histtype="step", color=CLASS_COLORS[k], lw=1.4)
        ax.set_ylabel("Density (per class)")
    ax.set_xlabel(axis_label(col))
    legend_above(ax)
    return save(fig, f"dist_{col}.png")


def plot_correlation(df, features, y):
    d = df[features].astype(float).copy()
    d["_y"] = y.astype(float)
    names = [pretty(c, short=True) for c in features] + ["Diabetes"]
    # Spearman rather than Pearson: insulin, pedigree function, pregnancies and age
    # are strongly right-skewed with long tails and many ties, so Pearson would be
    # dominated by a few extreme values; Spearman only needs monotone relationships,
    # is rank-based/outlier-robust, and also behaves sensibly against a 0/1 outcome.
    # Pairwise-complete observations are used, so each cell may use a different n.
    corr = d.corr(method="spearman").to_numpy()
    k = len(names)
    shown = np.ma.array(corr, mask=np.triu(np.ones((k, k), bool), k=1))
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(6.8, 5.9))
    im = ax.imshow(shown, cmap=cmap, vmin=-1, vmax=1)
    for i in range(k):
        for j in range(i + 1):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=11, fontweight="bold",
                    color="white" if abs(corr[i, j]) > 0.5 else "black")
    ax.set_xticks(range(k), names, rotation=45, ha="right", fontsize=11)
    ax.set_yticks(range(k), names, fontsize=11)
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Spearman correlation (ρ)")
    notna = d.notna().to_numpy().astype(int)
    return save(fig, "correlation_spearman.png"), int((notna.T @ notna).min())


def plot_missingness(df, y):
    cols = [c for c in df.columns if c != TARGET]
    miss = {k: df.loc[y == k, cols].isna().mean() * 100 for k in (0, 1)}
    order = (df[cols].isna().mean()).sort_values().index.tolist()   # most missing on top
    pos = np.arange(len(order))
    h = 0.38
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    for off, k in ((-h / 2, 0), (h / 2, 1)):
        vals = miss[k][order].to_numpy()
        n = int((y == k).sum())
        bars = ax.barh(pos + off, vals, height=h, color=CLASS_COLORS[k],
                       label=f"{CLASS_NAMES[k]} (n={n})")
        for b, v in zip(bars, vals):
            ax.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_yticks(pos, [pretty(c, short=True) for c in order])
    ax.set_xlim(0, max(10, max(m.max() for m in miss.values()) * 1.18))
    ax.set_xlabel("Missing values within class (%)")
    legend_above(ax)
    return save(fig, "missingness_by_class.png")


def mutual_information(df, features, y):
    rows = []
    for c in features:
        m = df[c].notna() & y.notna()                   # complete cases for THIS feature only
        yy = y[m].astype(int).to_numpy()
        if m.sum() < 20 or len(np.unique(yy)) < 2:
            rows.append((c, np.nan, int(m.sum())))
            continue
        X = df.loc[m, [c]].to_numpy(float)
        mi = np.mean([mutual_info_classif(X, yy, discrete_features=False, n_neighbors=5,
                                          random_state=s)[0] for s in range(5)])
        rows.append((c, float(mi), int(m.sum())))
    return pd.DataFrame(rows, columns=["feature", "mutual_info_nats", "n_used"]) \
             .sort_values("mutual_info_nats", ascending=False).reset_index(drop=True)


def plot_mi(mi):
    d = mi.iloc[::-1]
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    bars = ax.barh([pretty(c, short=True) for c in d["feature"]], d["mutual_info_nats"],
                   color="#555555")
    top = d["mutual_info_nats"].max()
    for b, v, n in zip(bars, d["mutual_info_nats"], d["n_used"]):
        ax.text(v + top * 0.02, b.get_y() + b.get_height() / 2, f"{v:.3f}  (n={n})",
                va="center", fontsize=9)
    ax.set_xlim(0, top * 1.45)
    ax.set_xlabel("Mutual information with diabetes outcome (nats)")
    return save(fig, "mutual_information.png")


# -------------------------------------------------------------------- main
def main():
    path = locate_file(sys.argv)
    sheet, hrow, header, body = load_raw(path)
    df, log_df, info = clean(header, body)

    df.to_csv(OUT_CLEAN, index=False, float_format="%.10g")
    log_df.to_csv(OUT_LOG, index=False)

    # ----- EDA
    EDA_DIR.mkdir(exist_ok=True)
    style()
    if TARGET not in df:
        sys.exit("No outcome column found; cleaning is done but EDA needs a target.")
    features = [c for c in df.columns if c != TARGET and df[c].notna().any()]
    empty = [c for c in df.columns if c != TARGET and c not in features]
    if empty:
        print("Note: columns with no usable values left out of the EDA plots:", ", ".join(empty))
    labelled = df[df[TARGET].notna()].reset_index(drop=True)    # EDA needs a known class
    y = labelled[TARGET].astype(int)
    figs = [plot_class_balance(y)]
    figs += [p for p in (plot_distribution(labelled, c, y) for c in features) if p]
    p, min_pairs = plot_correlation(labelled, features, y)
    figs.append(p)
    figs.append(plot_missingness(labelled, y))
    mi = mutual_information(labelled, features, y)
    mi.to_csv(EDA_DIR / "mutual_information.csv", index=False)
    figs.append(plot_mi(mi))

    # ----- summary
    n_after = len(df)
    print("\n" + "=" * 64)
    print("SUMMARY")
    print("=" * 64)
    print(f"File / sheet        : {path.name} / '{sheet}'  (header found at sheet row {hrow + 1})")
    print(f"Rows before         : {info['rows_before']}")
    print(f"Rows after          : {n_after}")
    print(f"Duplicates removed  : {info['n_dup']}  "
          f"({info['raw_dups']} rows were already identical as raw text; "
          f"{info['n_dup'] - info['raw_dups']} more found after normalising)")
    n_fixes = int(log_df.loc[log_df['fix'] != 'column_renamed', 'count'].sum())
    print(f"Cell-level fixes    : {n_fixes} (see {OUT_LOG})")
    print("Missing % per column (after cleaning, no imputation):")
    for c, v in (df.isna().mean() * 100).items():
        print(f"    {c:<24s}{v:6.1f} %")
    cnt = y.value_counts().reindex([0, 1]).fillna(0).astype(int)
    print(f"Class ratio         : {CLASS_NAMES[0]} {cnt[0]} ({100*cnt[0]/cnt.sum():.1f}%) : "
          f"{CLASS_NAMES[1]} {cnt[1]} ({100*cnt[1]/cnt.sum():.1f}%)  "
          f"= {cnt[0]/cnt[1]:.2f} : 1")
    if len(labelled) != n_after:
        print(f"  ({n_after - len(labelled)} rows with unknown outcome kept in the CSV, "
              f"excluded from the class-based figures)")
    if info["unparsed"]:
        print("Values that could not be interpreted (set to NaN):")
        for (c, v), n in info["unparsed"].most_common(10):
            print(f"    {c}: {v}  x{n}")
    print(f"Spearman heatmap uses pairwise-complete data; smallest pair n = {min_pairs}")
    print(f"Written: {OUT_CLEAN}, {OUT_LOG}, {len(figs)} figures + mutual_information.csv in {EDA_DIR}/")


if __name__ == "__main__":
    main()
