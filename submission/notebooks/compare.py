"""Paired repeated CV comparing four pre-specified Ridge treatments."""
import json
from collections import defaultdict
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, RepeatedKFold
from train import (BASE_DIR,CACHE_DIR,MODELS_DIR,MODEL_SPECS,ALPHAS,SEED,
                   N_SPLITS,N_REPEATS,make_pipeline,metrics)

METHODS=['A','B','C','D']
FLOOR=1e-8

def adjusted(train,test):
    means=train.groupby('draft_year').target_unadjusted.mean()
    return (train.target_unadjusted-train.draft_year.map(means)).to_numpy(float), (test.target_unadjusted-test.draft_year.map(means)).to_numpy(float)

def treatments(train,y):
    n=train.n_plays.to_numpy(float); s=train.target_variance.to_numpy(float)
    pooled=np.dot(n-1,s)/sum(n-1)
    # Method-of-moments between-player variance, subtract mean sampling variance.
    tau_raw=np.var(y,ddof=1)-np.mean(s/n)
    tau=max(tau_raw,FLOOR)
    k=pooled/tau
    smooth=((n-1)*s+5*pooled)/(n-1+5)
    w=1/(tau+smooth/n)
    return {'A':(y,np.ones(len(y))), 'B':(y,n/n.mean()),
            'C':(n/(n+k)*y,np.ones(len(y))), 'D':(y,w/w.mean())},tau_raw<FLOOR

def matrices(train,test,features):
    pre=make_pipeline(1,features)[:-1]
    return pre.fit_transform(train[features]),pre.transform(test[features])

def choose(train,features):
    scores=np.zeros((len(METHODS),len(ALPHAS)))
    for a,b in KFold(n_splits=5,shuffle=True,random_state=SEED).split(train):
        tr,te=train.iloc[a],train.iloc[b]
        y,z=adjusted(tr,te); tt,_=treatments(tr,y)
        X,V=matrices(tr,te,features)
        for i,method in enumerate(METHODS):
            target,w=tt[method]
            for j,alpha in enumerate(ALPHAS):
                pred=Ridge(alpha=alpha).fit(X,target,sample_weight=w).predict(V)
                scores[i,j]+=np.mean(abs(z-pred))
    return {m:ALPHAS[np.argmin(scores[i])] for i,m in enumerate(METHODS)}

def main():
    df=pd.read_parquet(CACHE_DIR/'wr_model_table.parquet')
    df=df[df.n_plays>=5].reset_index(drop=True)
    assert df.nfl_id.is_unique and df.target_variance.notna().all()
    folds=list(RepeatedKFold(n_splits=N_SPLITS,n_repeats=N_REPEATS,random_state=SEED).split(df))
    rows=defaultdict(list); errors=defaultdict(lambda:np.zeros((N_REPEATS,len(df))))
    predictions=defaultdict(lambda:np.zeros((N_REPEATS,len(df))))
    alphas=defaultdict(list); floors=0; median=int(df.n_plays.median())
    high=df.n_plays.to_numpy()>=df.n_plays.median()
    for f,(a,b) in enumerate(folds):
        tr,te=df.iloc[a],df.iloc[b]; y,z=adjusted(tr,te)
        tt,floor=treatments(tr,y);floors+=floor
        def record(key,pred):
            rows[key].append(metrics(z,pred));errors[key][f//N_SPLITS,b]=abs(z-pred);predictions[key][f//N_SPLITS,b]=pred
        record(('baseline','baseline'),np.zeros(len(b)))
        for name,spec in MODEL_SPECS.items():
            features=spec['features']; chosen=choose(tr,features)
            X,V=matrices(tr,te,features)
            for m in METHODS:
                target,w=tt[m];alpha=chosen[m];key=(name,m)
                alphas[key].append(alpha)
                record(key,Ridge(alpha=alpha).fit(X,target,sample_weight=w).predict(V))
        if (f+1)%20==0: print(f'Completed {f+1}/{len(folds)} folds',flush=True)
    rng=np.random.default_rng(SEED)
    bootstrap=rng.integers(len(df),size=(5000,len(df)))
    summary=[]
    for (name,m),r in rows.items():
        e=errors[name,m].mean(axis=0)
        base=errors[name,'A'].mean(axis=0) if m!='baseline' else e
        delta=e-base;ci=np.quantile(delta[bootstrap].mean(axis=1),[.025,.975])
        summary.append(dict(feature_set=name,method=m,**{k:np.mean([x[k] for x in r]) for k in ['MAE','RMSE','R2']},
                            player_mean_mae=e.mean(),high_play_MAE=e[high].mean(),MAE_delta_vs_A=delta.mean(),ci_low=ci[0],ci_high=ci[1],
                            chosen_alpha=np.median(alphas[name,m]) if m!='baseline' else np.nan))
    result=pd.DataFrame(summary)
    out=BASE_DIR/'report_assets';out.mkdir(exist_ok=True)
    result.to_csv(MODELS_DIR/'comparison_results.csv',index=False);result.to_csv(out/'comparison_results.csv',index=False)
    print(result.to_string(index=False),flush=True)
    y,_=adjusted(df,df);tt,floor=treatments(df,y)
    samples=df[['nfl_id','display_name','n_plays','target_variance']].copy()
    samples['weight_B']=tt['B'][1];samples['weight_D']=tt['D'][1]
    samples['label']=''
    # Choose min/max variance in each play-count tertile; six distinct players.
    for group,inds in zip(['few','middle','many'],np.array_split(samples.sort_values('n_plays').index,3)):
        subset=samples.loc[inds];samples.loc[subset.target_variance.idxmin(),'label']=group+' / steady';samples.loc[subset.target_variance.idxmax(),'label']=group+' / unsteady'
    samples[samples.label!=''].to_csv(out/'six_players.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,4));plot=result[result.method!='baseline'].pivot(index='method',columns='feature_set',values='MAE');plot.plot.bar(ax=ax,rot=0);ax.axhline(result.iloc[0].MAE,ls='--',color='black',label='Baseline');ax.set(ylabel='Mean fold MAE (yd/s²)',title='Pre-specified Ridge treatments');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    winners={}
    for name,spec in MODEL_SPECS.items():
        eligible=result[(result.feature_set==name)&(result.method!='A')&(result.ci_high<0)]
        if not eligible.empty:
            winner=eligible.sort_values('MAE_delta_vs_A').iloc[0];winners[name]=winner.method
    decision=dict(outer_folds=len(folds),tau_floor_outer_folds=int(floors),tau_floor_full=bool(floor),high_play_threshold=float(df.n_plays.median()),winners=winners,bootstrap_replicates=5000,mae_delta_basis='paired per-player MAE averaged over repeats',inner_centering='Each inner training fold computes class means and variance parameters; Phase 1 used outer means for inner tuning.')
    (out/'comparison_decision.json').write_text(json.dumps(decision,indent=2))
    # Do not change deployment unless a paired interval excludes zero in favor of treatment.
    if winners:
        metadata=json.loads((MODELS_DIR/'metadata.json').read_text());insights=json.loads((MODELS_DIR/'insights.json').read_text());samples_doc=json.loads((MODELS_DIR/'sample_prospects.json').read_text())
        for name,m in winners.items():
            spec=MODEL_SPECS[name];features=spec['features'];alpha=float(np.median(alphas[name,m]));target,w=tt[m]
            pipe=make_pipeline(alpha,features);pipe.fit(df[features],target,ridge__sample_weight=w)
            joblib.dump(pipe,MODELS_DIR/f"model_{name.replace('ridge_','')}.joblib")
            row=result[(result.feature_set==name)&(result.method==m)].iloc[0]
            cv={k+'_mean':float(row[k]) for k in ['MAE','RMSE','R2']}
            cv.update({k+'_std':float(np.std([x[k] for x in rows[name,m]],ddof=1)) for k in ['MAE','RMSE','R2']})
            metadata['cv_mae'][name]=cv['MAE_mean'];metadata['cv_metrics'][name]=cv;metadata['chosen_alpha'][name]=alpha;metadata['outer_fold_alphas'][name]=alphas[name,m]
            for rec in insights['cv_results']:
                if rec['model']==name:rec.update(cv)
            for rec in insights['ridge_coefficients']:
                if rec['model']==name:
                    i=features.index(rec['feature']);coef=pipe.named_steps['ridge'].coef_[i];scale=pipe.named_steps['scaler'].scale_[i];rec.update(coef_standardized=float(coef),coef_original_scale=float(coef/scale))
            pred=predictions[name,m].mean(axis=0)
            idx={int(v):i for i,v in enumerate(df.nfl_id)}
            for rec in insights['oof_actual_vs_predicted'][name]:rec['predicted_adjusted']=float(pred[idx[rec['nfl_id']]])
            for rec in samples_doc['samples']:
                if rec['model_used_for_oof']==name:rec['oof_prediction_adjusted']=float(pred[idx[rec['nfl_id']]])
        for doc in [metadata,insights,samples_doc]:doc['phase2_treatments']=winners
        for file,doc in [('metadata.json',metadata),('insights.json',insights),('sample_prospects.json',samples_doc)]: (MODELS_DIR/file).write_text(json.dumps(doc,indent=2))
    print(json.dumps(decision,indent=2))
    return result
if __name__=='__main__':main()
