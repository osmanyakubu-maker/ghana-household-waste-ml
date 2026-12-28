"""Produce reproducible geography-grouped residual diagnostics and conditional
region-level bootstrap of prior cross-fitted calibration, using aggregate data only.
No map geometry, coordinates or adjacency assumed.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--results',required=True);ap.add_argument('--recalibration',required=True);ap.add_argument('--figures',required=True)
    a=ap.parse_args();root=Path(a.results);figdir=Path(a.figures);figdir.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(root/'district_prevalence_comparison.csv')
    assert d['repeat'].nunique()==3
    d=d[d.model.isin(['HGB','Region × residence'])].copy()
    d['ae']=d.error.abs()
    reg=[]
    for (rep,region,model),q in d.groupby(['repeat','region','model']):
        reg.append(dict(repeat=rep,region=region,model=model,n_districts=len(q),mean_signed_error=q.error.mean(),mae=q.ae.mean(),weighted_signed_error=np.average(q.error,weights=q.weight),weighted_mae=np.average(q.ae,weights=q.weight),observed=np.average(q.observed,weights=q.weight)))
    pd.DataFrame(reg).to_csv(root/'region_district_error_by_repeat.csv',index=False)
    # Average residual for each district across three runs; descriptive visual.
    plot=d.groupby(['district','region','model'],as_index=False).agg(observed=('observed','mean'),predicted=('predicted','mean'),error=('error','mean'),mean_absolute_error=('ae','mean'),weight=('weight','mean'))
    plot.to_csv(root/'district_mean_predictions_by_model.csv',index=False)
    p=plot.pivot(index=['district','region'],columns='model',values=['mean_absolute_error','error','observed','predicted'])
    summary=pd.DataFrame({
      'district':p.index.get_level_values(0),'region':p.index.get_level_values(1),
      'hgb_mae':p[('mean_absolute_error','HGB')].to_numpy(),
      'geo_mae':p[('mean_absolute_error','Region × residence')].to_numpy(),
      'hgb_signed_error':p[('error','HGB')].to_numpy(),
      'geo_signed_error':p[('error','Region × residence')].to_numpy()})
    summary['mae_reduction']=summary.geo_mae-summary.hgb_mae
    summary.to_csv(root/'district_error_comparison.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False})
    fig=plt.figure(figsize=(7.2,7.2),layout='constrained')
    gs=fig.add_gridspec(2,2,height_ratios=[1,1.65])
    colors={'HGB':'#156C75','Region × residence':'#A64E26'}
    for j,m in enumerate(['HGB','Region × residence']):
        ax=fig.add_subplot(gs[0,j]);q=plot[plot.model==m]
        ax.plot([0,100],[0,100],color='0.5',lw=0.9,ls='--',zorder=0)
        ax.scatter(q.observed*100,q.predicted*100,s=11,alpha=.66,color=colors[m],edgecolor='none')
        ax.set(xlim=(-2,102),ylim=(-2,102),xlabel='Observed collection disposal (%)',ylabel='Predicted collection disposal (%)' if j==0 else '')
        ax.set_title(('A' if j==0 else 'B')+'  '+m,loc='left',fontweight='bold',fontsize=10)
        ax.grid(alpha=.15)
    ax=fig.add_subplot(gs[1,:])
    order=(plot[plot.model=='HGB'].groupby('region').apply(lambda q:np.average(q.observed,weights=q.weight),include_groups=False).sort_values().index.tolist())
    for j,regn in enumerate(order):
        for m,offset in [('HGB',-.16),('Region × residence',.16)]:
            q=plot[(plot.region==regn)&(plot.model==m)].error*100
            # All districts, then median. Small deterministic y-offset avoids exact overlap.
            ax.scatter(q,np.full(len(q),j+offset),c=colors[m],alpha=.55,s=12,edgecolor='none')
            ax.scatter([q.median()],[j+offset],c=colors[m],s=38,marker='D',edgecolor='white',lw=.7,zorder=4)
    ax.axvline(0,color='0.45',lw=1,linestyle='--')
    ax.set_yticks(range(len(order)),order);ax.invert_yaxis()
    ax.set_xlabel('Signed district prevalence error (percentage points)')
    ax.set_title('C  District-level errors grouped by region (diamonds: medians)',loc='left',fontweight='bold',fontsize=10)
    ax.grid(axis='x',alpha=.2)
    ax.legend(handles=[Line2D([0],[0],marker='o',color='none',markerfacecolor=colors[m],markeredgecolor='none',label=m) for m in colors],loc='upper center',bbox_to_anchor=(.5,-.16),frameon=False,ncol=2,fontsize=8)
    fig.savefig(figdir/'Figure_4_district_prevalence_error.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'},bbox_inches='tight')
    fig.savefig(figdir/'Figure_4_district_prevalence_error.png',dpi=300,bbox_inches='tight')
    plt.close(fig)
    # Regional ECE/Brier differences: 16 fixed held-out-region results.
    rr=pd.read_csv(a.recalibration)
    assert rr.region.nunique()==16
    rows=[]
    rng=np.random.default_rng(20261229); resamples=rng.integers(0,16,size=(5000,16))
    for metric in ['ece','brier','log_loss']:
        pp=rr.pivot(index='region',columns='method',values=metric)
        for m in ['Intercept only','Logistic recalibration']:
            diff=(pp[m]-pp['Unadapted']).to_numpy();bo=diff[resamples].mean(axis=1)
            rows.append(dict(contrast=m+' − Unadapted',metric=metric,point=diff.mean(),lower=np.quantile(bo,.025),upper=np.quantile(bo,.975),regions_better=int((diff<0).sum()),n_regions=16,bootstrap_draws=5000))
    pd.DataFrame(rows).to_csv(root/'paired_region_recalibration_bootstrap.csv',index=False)
    print('District diagnostics: HGB reduces repeat-mean absolute error in',int((summary.mae_reduction>0).sum()),'of 261 districts')
    print(pd.DataFrame(reg).groupby(['region','model'])[['mae','mean_signed_error']].mean().to_string())
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
