# Diabetes prediction: Random Forest vs XGBoost, code from ChatGPT and Claude

Blessing Obuh (25050263), Machine Learning and Neural Networks coursework.

Each folder holds one tool's code exactly as it was returned, unedited. The same two prompts went to both tools.

```
chatgpt/            final code from ChatGPT (after prompt 2)
  p1/               the cleaning script as first returned (prompt 1)
claude/             final code from Claude (after prompt 2)
  p1/
data/               the raw spreadsheet supplied with the assignment
```

## Running either version

Python 3.12. From inside `chatgpt/` or `claude/`:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp ../data/MLNN_assignment_data_2026A.xlsx .
python clean_and_explore.py          # -> diabetes_clean.csv, cleaning_log.csv, eda/
python train_and_evaluate.py --quick # smoke test, under a minute
python train_and_evaluate.py         # full run
```

Full-run times on a shared 6-core Linux machine: ChatGPT 58.7 min, Claude 20.2 min.
Each folder's own README explains its modelling choices.

## Reproducing the report

The report compares both tools on identical splits (seeds 11, 23, 37, 51, 79, ChatGPT's defaults).
`comparison/` holds my own two short scripts for that; neither tool's code is edited.

```bash
cd chatgpt && python clean_and_explore.py && python train_and_evaluate.py && cd ..
cd claude  && python clean_and_explore.py && python ../comparison/run_sameseed.py && cd ..
cd comparison && python compare_tools.py      # paired differences, ChatGPT vs Claude
```

Tables 2-3 and Figures 3-5 come from `claude/results_sameseed/`, Figures 1-2 from the two `eda/` folders.
