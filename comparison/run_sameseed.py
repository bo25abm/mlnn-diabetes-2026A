# Runs Claude's train_and_evaluate.py unchanged, only swapping in ChatGPT's seeds,
# so both tools are scored on identical train/test splits (same seed -> same split
# in both scripts, checked). The report's tables and model figures come from this run.
#
# Run from inside claude/ after clean_and_explore.py:
#     python ../comparison/run_sameseed.py      -> results_sameseed/
import os
import sys

sys.path.insert(0, os.getcwd())
import train_and_evaluate as t  # noqa: E402

t.FULL["seeds"] = [11, 23, 37, 51, 79]
t.FULL["out"] = "results_sameseed"
sys.argv = ["train_and_evaluate.py"]
t.main()
