"""Reliability of eligible player outcomes after class centering."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from train import BASE_DIR, CACHE_DIR, SEED

def icc(groups):
    # Unbalanced one-way ANOVA: n0=(N-sum(n_i²)/N)/(g-1).
    # Between variance=(MS_between-MS_within)/n0; ICC=between/(between+within).
    n=np.array([len(x) for x in groups]); m=np.array([x.mean() for x in groups])
    N=n.sum(); g=len(n); grand=np.dot(n,m)/N
    msb=np.dot(n,(m-grand)**2)/(g-1)
    msw=sum(((x-x.mean())**2).sum() for x in groups)/(N-g)
    n0=(N-np.dot(n,n)/N)/(g-1)
    between=(msb-msw)/n0
    return float(between/(between+msw)),float(msw),float(between),float(n0)

def main():
    df=pd.read_parquet(CACHE_DIR/'wr_model_table.parquet')
    plays=pd.read_parquet(CACHE_DIR/'wr_play_outcomes.parquet')
    assert df.nfl_id.is_unique and not plays.duplicated(['game_id','play_id','nfl_id']).any()
    means=df.groupby('draft_year').target_unadjusted.mean()
    p=plays[plays.nfl_id.isin(df.nfl_id)].copy()
    p['adjusted']=p.play_outcome-p.draft_year.map(means)
    grouped=p.groupby('nfl_id').adjusted
    pstats=grouped.agg(['count','mean','var']).reindex(df.nfl_id)
    assert np.allclose(pstats['count'],df.n_plays) and np.allclose(pstats['mean'],df.target,atol=1e-6)
    assert np.allclose(pstats['var'],df.target_variance)
    groups=[x.to_numpy() for _,x in grouped]
    value,within,between,n0=icc(groups)
    rng=np.random.default_rng(SEED)
    halves=np.empty((200,len(groups),2))
    for r in range(200):
        for i,x in enumerate(groups):
            shuffled=rng.permutation(x); a,b=np.array_split(shuffled,2)
            halves[r,i]=[a.mean(),b.mean()]
    def estimate(a):
        a=a-a.mean(axis=1,keepdims=True)
        denom=np.sqrt((a[:,:,0]**2).sum(axis=1)*(a[:,:,1]**2).sum(axis=1))
        return float(np.nanmean(np.divide((a[:,:,0]*a[:,:,1]).sum(axis=1),denom,out=np.full(len(a),np.nan),where=denom>0)))
    pearson=estimate(halves)
    boot=[estimate(halves[:,rng.integers(len(groups),size=len(groups)),:]) for _ in range(2000)]
    lo,hi=np.quantile(boot,[.025,.975])
    out=BASE_DIR/'report_assets';out.mkdir(exist_ok=True)
    result=dict(players=len(groups),plays=int(pstats['count'].sum()),icc=value,within_variance=within,between_variance=between,n0=n0,split_half_pearson=pearson,ci_low=float(lo),ci_high=float(hi),splits=200,bootstrap=2000)
    (out/'reliability.json').write_text(json.dumps(result,indent=2))
    se=np.sqrt(df.target_variance/df.n_plays)
    fig,ax=plt.subplots(figsize=(7,4));ax.scatter(df.n_plays,se,alpha=.75);ax.set(xlabel='Eligible plays per player',ylabel='Standard error (yd/s²)',title='Outcome precision vs. play count');fig.tight_layout();fig.savefig(out/'reliability.png',dpi=160);plt.close(fig)
    print(json.dumps(result,indent=2))
    return result
if __name__=='__main__': main()
