# %% [markdown]
# # Training and reliability experiment
# Run from the submission folder or notebooks folder. The raw dataset is required
# by default. A clearly labelled cache-only verification is possible with
# PHASE2_USE_CACHE=1 and the original Phase 1 parquet files.
# %%
import os, sys
from pathlib import Path
root=Path.cwd()
if root.name=='notebooks': root=root.parent
assert (root/'notebooks'/'train.py').is_file(), 'Run from submission or notebooks'
sys.path.insert(0,str(root/'notebooks'))
os.chdir(root)
# %% [markdown]
# ## 1. Data preparation
# %%
import data_prep
if os.environ.get('PHASE2_USE_CACHE')=='1':
    for name in ['wr_play_outcomes.parquet','wr_model_table.parquet']:
        assert (data_prep.CACHE_DIR/name).is_file(),name
    print('CACHE-ONLY VERIFICATION: supplied Phase 1 parquet files; raw ETL not rerun.')
else:
    assert data_prep.main()==0
# %% [markdown]
# ## 2. Phase 1 training
# %%
import train
# Reproduce Phase 1 in a separate output directory; preserve deployed model files.
original_models=train.MODELS_DIR
train.MODELS_DIR=root/'report_assets'/'phase1_reproduction'
train.MODELS_DIR.mkdir(parents=True,exist_ok=True)
try:
    assert train.main()==0
finally:
    train.MODELS_DIR=original_models
# %% [markdown]
# ## 3. Reliability
# %%
import reliability
reliability.main()
# %% [markdown]
# ## 4. Treatment comparison
# %%
import compare
compare.main()
# %% [markdown]
# ## 5. Visual results
# %%
from IPython.display import Image,display
for name in ['reliability.png','comparison.png']:
    display(Image(filename=str(root/'report_assets'/name)))
