"""Additional exploratory analyses for the 2021 PHC transfer revision.

Requires original v1.0.1 package (scripts/strengthening_analysis.py) and exact
GSS ZIP; outputs aggregate data only. No publication or individual decisions.
"""
import argparse, hashlib, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-zip',required=True)
    ap.add_argument('--original-package',required=True)
    ap.add_argument('--output',required=True)
    args=ap.parse_args()
    root=Path(args.original_package)
    config=json.loads((root/'analysis_config.json').read_text())
    with open(args.data_zip,'rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==config['expected_zip_sha256'], 'Wrong source ZIP'
    sys.path.insert(0,str(root/'scripts'))
    from strengthening_analysis import load_data, make_hgb
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    d,X,y,w,g,r=load_data(args.data_zip,config['csv_member'])
    u=d.urbrur.to_numpy()
    assert len(y)==835697 and len(np.unique(g))==261
    print('Loaded exact archived dataset',len(y),flush=True)
    seed=2026
    # Exact original first repeat; compare household-random CV with same learner,
    # training cap, seed and folds. This is a sensitivity analysis, not a paired
    # test on identical outer test sets.
    scores={name:np.full(len(y),np.nan) for name in ['HGB','Residence','Region','Region × residence','Constant']}
    rows=[]
    def metrics(ix,p):
        return dict(roc_auc=roc_auc_score(y[ix],p,sample_weight=w[ix]),
                    average_precision=average_precision_score(y[ix],p,sample_weight=w[ix]),
                    brier=brier_score_loss(y[ix],p,sample_weight=w[ix]),
                    log_loss=log_loss(y[ix],p,sample_weight=w[ix],labels=[0,1]))
    def empirical(fit,te,cols):
        t=pd.DataFrame({k:d[k].to_numpy()[fit] for k in cols})
        t['mass']=w[fit];t['col']=w[fit]*y[fit]
        tab=t.groupby(cols)[['mass','col']].sum()
        tab['p']=tab.col/tab.mass
        z=pd.DataFrame({k:d[k].to_numpy()[te] for k in cols})
        return z.join(tab.p,on=cols).p.fillna(np.average(y[fit],weights=w[fit])).to_numpy()
    for design,splits in [('District',StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=seed).split(X,y,g)),('Random household',StratifiedKFold(n_splits=4,shuffle=True,random_state=seed).split(X,y))]:
        for fold,(tr,te) in enumerate(splits,1):
            if design=='District': assert not set(g[tr])&set(g[te])
            fit=np.sort(np.random.default_rng(seed+fold).choice(tr,size=min(200000,len(tr)),replace=False))
            m=make_hgb(80);m.fit(X.iloc[fit],y[fit],model__sample_weight=w[fit])
            p=m.predict_proba(X.iloc[te])[:,1]
            rows.append(dict(design=design,fold=fold,model='HGB',n_test=len(te),**metrics(te,p)))
            if design=='District':
                scores['HGB'][te]=p
                for name,cols in [('Residence',['urbrur']),('Region',['region']),('Region × residence',['region','urbrur']),('Constant',[])]:
                    pp=empirical(fit,te,cols) if cols else np.full(len(te),np.average(y[fit],weights=w[fit]))
                    scores[name][te]=pp;rows.append(dict(design=design,fold=fold,model=name,n_test=len(te),**metrics(te,pp)))
            pd.DataFrame(rows).to_csv(out/'split_and_baseline_metrics.csv',index=False)
            print(design,fold,rows[-1 if design!='District' else -5]['roc_auc'],flush=True)
        if design=='District':
            # Expected fractional selection at tied boundary: random tie break
            # (no outcome sorting); exact weighted budget. Equal-share variant
            # takes the same share of each residence group.
            ix=np.arange(len(y)); fullgap=np.sum(w*(1-y))
            def select(p,b,ii):
                order=ii[np.argsort(p[ii],kind='stable')]
                cw=np.cumsum(w[order]); target=b*cw[-1]
                cut=p[order[min(np.searchsorted(cw,target),len(ii)-1)]]
                low=ii[p[ii]<cut]; tie=ii[p[ii]==cut]
                sel=np.zeros(len(y)); sel[low]=1
                sel[tie]=np.clip((target-w[low].sum())/w[tie].sum(),0,1)
                return sel
            budgetrows=[]; districtrows=[]
            for model,p in scores.items():
                assert np.isfinite(p).all()
                for b in [.05,.10,.20,.30]:
                    for allocation in ['National','Equal share by residence']:
                        if allocation!='National' and model!='HGB': continue
                        # Random baseline is a genuinely constant national score.
                        pp=np.zeros(len(y)) if model=='Constant' else p
                        s=select(pp,b,ix) if allocation=='National' else sum(select(pp,b,np.flatnonzero(u==k)) for k in np.unique(u))
                        sw=s*w; wg=sw*(1-y); row=dict(model=model,allocation=allocation,budget=b,precision=wg.sum()/sw.sum(),recall=wg.sum()/fullgap,lift=(wg.sum()/sw.sum())/(fullgap/w.sum()),weighted_budget=sw.sum()/w.sum())
                        for k in ['Urban','Rural']:
                            mask=u==k
                            row[k.lower()+'_selection_rate']=sw[mask].sum()/w[mask].sum()
                            row[k.lower()+'_gap_recall']=wg[mask].sum()/np.sum(w[mask]*(1-y[mask]))
                        budgetrows.append(row)
                a=pd.DataFrame(dict(district=g,region=r,weight=w,observed=w*y,predicted=w*p))
                aa=a.groupby(['district','region'],as_index=False).sum()
                aa['observed']/=aa.weight;aa['predicted']/=aa.weight;aa['error']=aa.predicted-aa.observed;aa['model']=model
                districtrows.append(aa)
            pd.DataFrame(budgetrows).to_csv(out/'audit_budget_comparison.csv',index=False)
            dd=pd.concat(districtrows); dd.to_csv(out/'district_prevalence_comparison.csv',index=False)
            from scipy.stats import spearmanr
            dr=[]
            for name,a in dd.groupby('model'):
                dr.append(dict(model=name,n_districts=len(a),mae=a.error.abs().mean(),population_weighted_mae=np.average(a.error.abs(),weights=a.weight),rmse=np.sqrt(np.mean(a.error**2)),spearman=spearmanr(a.observed,a.predicted).statistic))
            pd.DataFrame(dr).to_csv(out/'district_prevalence_summary.csv',index=False)
            print('District audit and prevalence comparisons saved',flush=True)
    # Leave region out; preserve base model specifications. Recalibration
    # uses only other districts WITHIN target region, cross-fitted via GroupKFold.
    # This is adaptation using labelled local data, NOT zero-shot validation.
    def ece(y0,p,ww):
        bi=np.clip(np.digitize(p,np.linspace(0,1,11))-1,0,9)
        return sum(np.sum(ww[m])*abs(np.average(y0[m]-p[m],weights=ww[m])) for b in range(10) if (m:=bi==b).any())/ww.sum()
    regional=[]
    for i,reg in enumerate(sorted(np.unique(r))):
        te=np.flatnonzero(r==reg); tr=np.flatnonzero(r!=reg)
        fit=np.sort(np.random.default_rng(9000+i).choice(tr,size=min(100000,len(tr)),replace=False))
        m=make_hgb(70);m.fit(X.iloc[fit],y[fit],model__sample_weight=w[fit])
        prob=m.predict_proba(X.iloc[te])[:,1]
        z=logit(np.clip(prob,1e-6,1-1e-6)); yy=y[te]; ww=w[te]
        calibrated={'Unadapted':prob,'Intercept only':np.full(len(te),np.nan),'Logistic recalibration':np.full(len(te),np.nan)}
        nsplit=min(4,len(np.unique(g[te])))
        for ca,ev in GroupKFold(n_splits=nsplit,shuffle=True,random_state=8123).split(z,yy,g[te]):
            assert not set(g[te][ca])&set(g[te][ev])
            assert len(np.unique(yy[ca]))==2
            bias=brentq(lambda a:np.average(expit(z[ca]+a)-yy[ca],weights=ww[ca]),-40,40)
            calibrated['Intercept only'][ev]=expit(z[ev]+bias)
            lr=LogisticRegression(C=1e6,max_iter=1000).fit(z[ca,None],yy[ca],sample_weight=ww[ca])
            calibrated['Logistic recalibration'][ev]=lr.predict_proba(z[ev,None])[:,1]
        for name,p in calibrated.items():
            assert np.isfinite(p).all()
            regional.append(dict(region=reg,method=name,n_test=len(te),n_districts=len(np.unique(g[te])),calibration_folds=nsplit,observed=np.average(yy,weights=ww),predicted=np.average(p,weights=ww),ece=ece(yy,p,ww),brier=brier_score_loss(yy,p,sample_weight=ww),log_loss=log_loss(yy,p,sample_weight=ww,labels=[0,1])))
        pd.DataFrame(regional).to_csv(out/'regional_recalibration.csv',index=False)
        print('Region',reg,[(x['method'],round(x['ece'],4)) for x in regional[-3:]],flush=True)

if __name__=='__main__':main()
