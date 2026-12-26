"""Audit original cached targets and Phase 1 baseline."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold
from sklearn.metrics import r2_score
from train import CACHE_DIR, BASE_DIR, TRACKING_FEATURES, SEED, N_SPLITS, N_REPEATS
def main():
    df = pd.read_parquet(CACHE_DIR/'wr_model_table.parquet')
    means = df.groupby('draft_year').target_unadjusted.transform('mean')
    print('Max stored target discrepancy:', (df.target-(df.target_unadjusted-means)).abs().max())
    assert np.allclose(df.target,df.target_unadjusted-means)
    scores=[]
    for tr,te in RepeatedKFold(n_splits=N_SPLITS,n_repeats=N_REPEATS,random_state=SEED).split(df):
        m=df.iloc[tr].groupby('draft_year').target_unadjusted.mean()
        y=df.iloc[te].target_unadjusted-df.iloc[te].draft_year.map(m)
        scores.append(r2_score(y,np.zeros(len(y))))
    print('Mean fold baseline R2:',np.mean(scores))
    stats=df.groupby('draft_year')[TRACKING_FEATURES].agg(['count','mean','std'])
    print(stats.to_string())
    stats.to_csv(BASE_DIR/'report_assets'/'tracking_by_year.csv')
if __name__=='__main__': main()
