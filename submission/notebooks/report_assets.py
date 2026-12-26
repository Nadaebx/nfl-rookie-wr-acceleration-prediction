"""Reproducible report graphics from the supplied processed data."""
from train import BASE_DIR,CACHE_DIR,MODELS_DIR
import pandas as pd
import matplotlib.pyplot as plt
import shutil

def main():
    out=BASE_DIR/'report_assets';out.mkdir(exist_ok=True)
    d=pd.read_parquet(CACHE_DIR/'wr_model_table.parquet')
    p=pd.read_parquet(CACHE_DIR/'wr_play_outcomes.parquet')
    stages=['WRs with ≥1 valid play','WRs with ≥5 plays','With both feature blocks','Complete 13 features']
    counts=[p.nfl_id.nunique(),len(d),int(d.has_both_blocks.sum()),int(d.complete_all_features.sum())]
    funnel=pd.DataFrame({'stage':stages,'count':counts});funnel.to_csv(out/'player_funnel.csv',index=False)
    fig,ax=plt.subplots(figsize=(7,4));bars=ax.barh(stages[::-1],counts[::-1]);ax.bar_label(bars);ax.set(xlim=(0,max(counts)*1.15),title='Eligible-player funnel (cached data)',xlabel='Players');fig.tight_layout();fig.savefig(out/'player_funnel.png',dpi=160);plt.close(fig)
    d.groupby('draft_year').target_unadjusted.agg(['count','mean','std']).to_csv(out/'season_shift.csv')
    fig,ax=plt.subplots(figsize=(7,4));ax.hist(d.target,bins=12,color='#32768f',edgecolor='white');ax.set(xlabel='Class-adjusted outcome (yd/s²)',ylabel='Players',title='Target distribution');fig.tight_layout();fig.savefig(out/'target_distribution.png',dpi=160);plt.close(fig)
    shutil.copyfile(MODELS_DIR/'cv_results.csv',out/'phase1_cv_results.csv')
    fig,ax=plt.subplots(figsize=(10,3));ax.axis('off')
    nodes=[('Kaggle raw data',.09),('Data preparation',.29),('Ridge pipelines',.49),('FastAPI',.69),('Streamlit UI',.89)]
    for title,x in nodes:ax.text(x,.55,title,ha='center',va='center',bbox=dict(boxstyle='round,pad=.55',facecolor='#d5ebf1',edgecolor='#32768f'),transform=ax.transAxes,fontsize=9)
    for (_,x),(_,nx) in zip(nodes,nodes[1:]):ax.annotate('',xy=(nx-.08,.55),xytext=(x+.08,.55),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',color='#253b50'))
    ax.text(.49,.16,'Offline: reliability, CV, metrics and saved models',ha='center',transform=ax.transAxes);fig.tight_layout();fig.savefig(out/'architecture.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
