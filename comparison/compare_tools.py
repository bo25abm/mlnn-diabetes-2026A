# Paired comparison of the two tools on identical splits (run after both full runs, from comparison/).
import pandas as pd
gp = pd.read_csv("../chatgpt/model_results/per_run_metrics.csv")
cl = pd.read_csv("../claude/results_sameseed/per_run_metrics.csv")
gp = gp.assign(model=gp.model.map({"Random Forest": "rf", "XGBoost": "xgb"}), split=gp.fraction.map({"75/25": "75_25", "50/50": "50_50"}),
               rule=gp.threshold_type.map({"0.5": "0.5", "recall_target_0.80": "rec"}))
cl = cl.assign(rule=cl.threshold_rule.map({"0.5": "0.5", "recall>=0.80": "rec"}))
k = ["model", "split", "seed", "rule"]
m = gp[k + ["roc_auc", "average_precision", "recall", "precision", "f1", "brier_score"]].merge(
    cl[k + ["roc_auc", "average_precision", "recall", "precision", "f1", "brier"]].rename(columns={"brier": "brier_score"}), on=k, suffixes=("_gpt", "_cl"))
print(len(m), "paired rows")
r = m[m.rule == "rec"]
for met in ["roc_auc", "average_precision", "recall", "precision", "f1", "brier_score"]:
    d = r[f"{met}_gpt"] - r[f"{met}_cl"]
    print(f"{met:18s} gpt-claude mean {d.mean():+.4f} sd {d.std():.4f}  gpt better in {(d > 0).sum()}/{len(d)}")
print(r.groupby(["model", "split"])[["roc_auc_gpt", "roc_auc_cl", "recall_gpt", "recall_cl", "precision_gpt", "precision_cl"]].mean().round(3))
s = pd.read_csv("../claude/results_sameseed/summary_mean_sd.csv"); print(s.to_string(index=False))
