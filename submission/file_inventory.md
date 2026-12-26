# File inventory
- README.md: exact installation, training, API/UI and ZIP commands
- requirements.txt: pinned dependencies (original plus Phase 2 additions)
- notebooks/data_prep.py: raw CSV streaming / target creation
- notebooks/diagnose.py: optional raw-data diagnostic
- notebooks/train.py: original Phase 1 training, unchanged
- notebooks/audit.py: checks class centering and baseline R²
- notebooks/reliability.py: ICC, split-half and standard error
- notebooks/compare.py: paired 100-fold comparison and deployment gate
- notebooks/train_notebook.py: Jupytext notebook source
- notebooks/train.ipynb: executed training notebook (cache-only)
- notebooks/execute_local.py: fallback fresh process IPython runner
- notebooks/report_assets.py: charts and tables
- notebooks/test_api.py / test_ui.py: API and in-process UI tests
- notebooks/target_and_split.md: target, eligibility, evaluation protocol
- models/: deployed Phase 1 artifacts and new comparison_results.csv
- app/backend/ and app/frontend/: original web app with bug fixes
- eda/: copied source and regenerated, unexecuted supporting notebook
- report_assets/: computed results, figures, test logs, and Phase 1 reproduction
- cache/wr_model_table.parquet and wr_play_outcomes.parquet: supplied processed
  data for working-bundle verification; excluded by final ZIP builder
- COMPLETION_REPORT.md: implementation audit, results and blockers

Raw dataset link: https://www.kaggle.com/competitions/nfl-big-data-bowl-2027
Dataset license was not included; check Kaggle competition terms before redistribution.
Report and slide PDFs were not supplied. Do not treat completion report as the final report.
