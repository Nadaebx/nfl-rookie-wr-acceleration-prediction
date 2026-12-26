# Opportunity-Aware Prediction of NFL Movement from Combine Tracking (Phase 1)

## Question
From pre-draft NFL Combine data, can we predict how hard a rookie wide receiver
accelerates right after the snap? Outcome = mean per-player maximum acceleration
(yd/s^2) over eligible rookie-season plays, adjusted for the player's rookie
draft class.

## Dataset
Download from Kaggle:
https://www.kaggle.com/competitions/nfl-big-data-bowl-2027

Extract the release folder and point `DATA_DIR` at it:

    DATA_DIR="/path/to/nfl-big-data-bowl-2027"

Set the environment variable before training (no machine-specific default):
- PowerShell: `$env:DATA_DIR = "C:\path\to\nfl-big-data-bowl-2027"`
- Linux/macOS: `export DATA_DIR="/path/to/nfl-big-data-bowl-2027"`

## Install (clean machine)
Python 3.11+, then:

    python -m venv .venv
    .venv\Scripts\activate  # Windows; Linux/macOS: source .venv/bin/activate
    pip install -r requirements.txt

## Train
Run these two scripts, in order, from the `submission` folder:

    python notebooks/data_prep.py
    python notebooks/train.py

`data_prep.py` streams the game_tracking CSVs in chunks and writes
`cache/wr_play_outcomes.parquet` and `cache/wr_model_table.parquet`.
`train.py` runs 5-fold CV repeated 20 times (class-mean adjusted target,
extended alpha grid), fits the two Ridge pipelines on all eligible players, and
writes `models/` (model_conventional.joblib, model_tracking.joblib,
metadata.json, sample_prospects.json, insights.json, cv_results.csv).

## Run the app
Backend (FastAPI), from the `submission` folder:

    uvicorn app.backend.main:app --port 8000

Frontend (Streamlit), from the `submission` folder (separate terminal):

    streamlit run app/frontend/app.py

Then open http://localhost:8501. The frontend calls the API at
`API_URL` (default http://127.0.0.1:8000).

The app runs using the saved models in `models/`; it does not need the raw
dataset once `train.py` has been run.

## Results summary
Target = player mean - rookie class mean (adjusted for a season-level
measurement shift, cause unknown).  Compared only with the class-mean baseline:

| Model | MAE | RMSE | R2 |
|---|---:|---:|---:|
| class-mean baseline | 0.1491 | 0.1938 | -0.1085 |
| Ridge, conventional | 0.1536 | 0.1970 | -0.1546 |
| Ridge, conventional + tracking | 0.1529 | 0.1970 | -0.1527 |

Ridge does not beat the class-mean baseline; this is reported plainly.

## Important scope note
The 510 supplied players were drafted or signed, so results do not apply to all
Combine prospects. Eligible rookie-season WR players: 76 (68 have both feature
blocks; 18 have complete values for all 13 features).


## Phase 2 — verified from the supplied Phase 1 caches

The original Phase 1 deployment remains unchanged: none of B, C or D had
a paired 95% MAE-difference interval entirely below zero. The raw CSVs were
not included in the original ZIP. The working package contains the two
original ML parquet caches so the experiments can be rerun without inventing data.

After setting DATA_DIR and running data_prep.py, or using the supplied caches:

    python notebooks/audit.py
    python notebooks/reliability.py
    python notebooks/compare.py
    python notebooks/report_assets.py
    python notebooks/test_api.py
    python notebooks/test_ui.py

To reproduce the combined notebook from its Python source:

    python -m jupytext --to ipynb notebooks/train_notebook.py -o notebooks/train.ipynb
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=900 notebooks/train.ipynb

The notebook defaults to rebuilding data from raw CSVs. To explicitly use
the supplied caches instead, set PHASE2_USE_CACHE=1 (PowerShell:
`$env:PHASE2_USE_CACHE = "1"`; Bash: `export PHASE2_USE_CACHE=1`).
Clear that variable for a full raw-data run. The notebook reproduces Phase 1
into report_assets/phase1_reproduction, preserving the deployed files.
The supplied notebook was executed cell-by-cell in a fresh IPython process
with saved outputs because Jupyter kernel sockets were blocked here;
standard nbconvert execution must still be tested on a normal machine.

## Supporting EDA

Set DATA_DIR, then run from submission:

    python eda/etl.py
    python -m jupytext --to ipynb eda/nfl_bdb2027_eda.py
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 eda/nfl_bdb2027_eda.ipynb

EDA source repairs are unverified without the raw CSVs; the EDA notebook
is not executed. The older success_index is superseded, not the primary target.
Do not use old EDA figures as evidence of the new run.

