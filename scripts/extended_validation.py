"""Reproduce all three original district repeats and compare geographical rules
with HGB; random household sensitivity; paired conditional district bootstrap.
No individual data or predictions are written. Original package & source ZIP required.
"""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedGroupKFold,StratifiedKFold
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
from threadpoolctl import threadpool_limits

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-zip',required=True);ap.add_argument('--original-package',required=True);ap.add_argument('--output',required=True);ap.add_argument('--bootstrap',type=int,default=500)
    args=ap.parse_args();root=Path(args.original_package);out=Path(args.output);out.mkdir(exist_ok=True,parents=True)
    conf=json.loads((root/'analysis_config.json').read_text())
    with open(args.data_zip,'rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==conf['expected_zip_sha256']
    sys.path.insert(0,str(root/'scripts'))
    from strengthening_analysis import load_data,make_hgb
    d,X,y,w,g,r=load_data(args.data_zip,conf['csv_member']);u=d.urbrur.to_numpy()
    districts,gi=np.unique(g,return_inverse=True);nd=len(districts);n=len(y)
    assert (n,nd)==(835697,261); assert set(u)=={'Urban','Rural'}
    weight=np.bincount(gi,weights=w,minlength=nd);obs=np.bincount(gi,weights=w*y,minlength=nd)/weight
    regions=pd.DataFrame({'district':g,'region':r}).drop_duplicates().set_index('district').loc[districts,'region'].to_numpy()
    archived=pd.read_csv(root/'aggregate_results/primary/repeated_model_metrics.csv')
    archive=archived[archived.model=='Histogram gradient boosting'].set_index(['repeat','fold'])
    models=['HGB','Residence','Region','Region × residence','Constant']
    idx=np.arange(n); strata={s:np.flatnonzero(u==s) for s in ['Urban','Rural']}
    C=np.random.default_rng(20261228).multinomial(nd,np.full(nd,1/nd),size=args.bootstrap); 
    metrics_rows=[]; audit_rows=[]; district_rows=[]; summary_rows=[]; pooled_rows=[]; boot_rows=[]
    # Same paired multiplicities are used across models and repeats. Bootstrap
    # is conditional on fitted OOF predictions and not a refit bootstrap.
    def empirical(fit,te,cols):
        t=pd.DataFrame({k:d[k].to_numpy()[fit] for k in cols});t['mass']=w[fit];t['col']=w[fit]*y[fit]
        tab=t.groupby(cols)[['mass','col']].sum();tab['p']=tab.col/tab.mass
        z=pd.DataFrame({k:d[k].to_numpy()[te] for k in cols})
        return z.join(tab.p,on=cols).p.fillna(np.average(y[fit],weights=w[fit])).to_numpy()
    def metrics(te,p):
        return dict(roc_auc=roc_auc_score(y[te],p,sample_weight=w[te]),average_precision=average_precision_score(y[te],p,sample_weight=w[te]),brier=brier_score_loss(y[te],p,sample_weight=w[te]),log_loss=log_loss(y[te],p,sample_weight=w[te],labels=[0,1]))
    def prepare(p,ii):
        ix=ii[np.argsort(p[ii],kind='stable')];pp=p[ix]
        starts=np.r_[0,np.flatnonzero(np.diff(pp)!=0)+1]; ends=np.r_[starts[1:],len(ix)]
        return ix,starts,ends,w[ix],w[ix]*(1-y[ix]),gi[ix],(u[ix]=='Urban')
    def audit_one(prep,b,mult):
        ix,starts,ends,ww,wg,gg,urban=prep
        a=ww if mult is None else ww*mult[gg]
        gaps=wg if mult is None else wg*mult[gg]
        cw=np.cumsum(a);total=cw[-1]
        if total==0:return np.zeros(4)
        goal=b*total;k=min(np.searchsorted(cw,goal),len(cw)-1);j=np.searchsorted(starts,k,side='right')-1
        lo=starts[j];hi=ends[j];before=cw[lo-1] if lo else 0.
        amount=cw[hi-1]-before
        f=(goal-before)/amount if amount>0 else 0.
        f=np.clip(f,0,1)
        gs=gaps[:lo].sum()+f*gaps[lo:hi].sum()
        us=a[:lo][urban[:lo]].sum()+f*a[lo:hi][urban[lo:hi]].sum()
        ug=gaps[:lo][urban[:lo]].sum()+f*gaps[lo:hi][urban[lo:hi]].sum()
        return np.array([goal,gs,us,ug])
    def audit(preps,b,mult=None):
        z=sum((audit_one(p,b,mult) for p in preps),start=np.zeros(4));sw,sg,su,sug=z
        mw=w if mult is None else w*mult[gi];gaps=mw*(1-y)
        urb=u=='Urban';uc=mw[urb].sum();rc=mw[~urb].sum();ug=gaps[urb].sum();rg=gaps[~urb].sum();gap=ug+rg
        return np.array([sg/sw,sg/gap,su/uc,(sw-su)/rc,sug/ug,(sg-sug)/rg])
    keys=['precision','recall','urban_selection_rate','rural_selection_rate','urban_gap_recall','rural_gap_recall']
    pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
    posmass=np.bincount(gi[pos],weights=w[pos],minlength=nd);negmass=np.bincount(gi[neg],weights=w[neg],minlength=nd)
    neg_idx=[neg[gi[neg]==j] for j in range(nd)]
    def concordance(p):
        # Exact pairwise weighted AUC, decomposed by positive and negative district.
        pp=p[pos]; pw=w[pos];pg=gi[pos]
        q=np.zeros((nd,nd))
        for j,ix in enumerate(neg_idx):
            order=ix[np.argsort(p[ix],kind='stable')];s=p[order];cum=np.r_[0,np.cumsum(w[order])]
            left=np.searchsorted(s,pp,side='left');right=np.searchsorted(s,pp,side='right')
            q[:,j]=np.bincount(pg,weights=pw*(cum[left]+cum[right])*0.5,minlength=nd)
        exact=q.sum()/(posmass.sum()*negmass.sum())
        assert abs(exact-roc_auc_score(y,p,sample_weight=w))<1e-10
        return np.einsum('bi,ij,bj->b',C,q,C,optimize=True)/((C@posmass)*(C@negmass))
    for rep,seed in enumerate(conf['outer_seeds'],1):
        scores={name:np.full(n,np.nan) for name in models}
        for design,split in [('District',StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=seed).split(X,y,g)),('Random household',StratifiedKFold(n_splits=4,shuffle=True,random_state=seed).split(X,y))]:
            for fold,(tr,te) in enumerate(split,1):
                if design=='District': assert not set(g[tr])&set(g[te])
                fit=np.sort(np.random.default_rng(seed+fold).choice(tr,size=min(200000,len(tr)),replace=False))
                with threadpool_limits(limits=6):
                    m=make_hgb(80);m.fit(X.iloc[fit],y[fit],model__sample_weight=w[fit]);p=m.predict_proba(X.iloc[te])[:,1]
                mm=metrics(te,p)
                metrics_rows.append(dict(repeat=rep,seed=seed,design=design,fold=fold,model='HGB',n_test=len(te),**mm))
                if design=='District':
                    assert abs(mm['roc_auc']-archive.loc[(rep,fold),'roc_auc'])<1e-10, (rep,fold,mm['roc_auc'])
                    scores['HGB'][te]=p
                    for name,cols in [('Residence',['urbrur']),('Region',['region']),('Region × residence',['region','urbrur']),('Constant',[])]:
                        pp=empirical(fit,te,cols) if cols else np.full(len(te),np.average(y[fit],weights=w[fit]))
                        scores[name][te]=pp;metrics_rows.append(dict(repeat=rep,seed=seed,design=design,fold=fold,model=name,n_test=len(te),**metrics(te,pp)))
                pd.DataFrame(metrics_rows).to_csv(out/'split_and_baseline_metrics.csv',index=False)
                print('Repeat',rep,design,'fold',fold,'AUC',mm['roc_auc'],flush=True)
        # All scores are completed for this repeat.
        boot={};ppoints={}
        for name,p in scores.items():
            assert np.isfinite(p).all()
            pooled_rows.append(dict(repeat=rep,model=name,**metrics(idx,p)))
            pred=np.bincount(gi,weights=w*p,minlength=nd)/weight;err=pred-obs
            district_rows.extend(dict(repeat=rep,district=di,region=reg,weight=wt,observed=o,predicted=pr,error=e,model=name) for di,reg,wt,o,pr,e in zip(districts,regions,weight,obs,pred,err))
            summary_rows.append(dict(repeat=rep,model=name,mae=np.mean(abs(err)),population_weighted_mae=np.average(abs(err),weights=weight),rmse=np.sqrt(np.mean(err**2)),spearman=spearmanr(obs,pred).statistic))
            if name in ('HGB','Region × residence'):
                # Add exact paired-bootstrap AUC, pooled Brier, district MAE.
                bsum=np.bincount(gi,weights=w*(p-y)**2,minlength=nd)
                boot[name]={'auc':concordance(p),'brier':(C@bsum)/(C@weight),'district_mae':(C@abs(err))/nd,'weighted_mae':(C@(weight*abs(err)))/(C@weight)}
                ppoints[name]={'auc':roc_auc_score(y,p,sample_weight=w),'brier':brier_score_loss(y,p,sample_weight=w),'district_mae':np.mean(abs(err)),'weighted_mae':np.average(abs(err),weights=weight)}
            for allocation in ['National','Equal share by residence']:
                if allocation!='National' and name!='HGB':continue
                p2=np.zeros(n) if name=='Constant' else p
                preps=[prepare(p2,idx)] if allocation=='National' else [prepare(p2,ix) for ix in strata.values()]
                for b in [.05,.10,.20,.30]:
                    a=audit(preps,b);audit_rows.append(dict(repeat=rep,model=name,allocation=allocation,budget=b,**dict(zip(keys,a))))
                if name in ['HGB','Region × residence']:
                    lab=name+' | '+allocation
                    # Resample districts jointly; recalculates the weighted cutoff
                    # inside each draw, preserving randomized tie handling.
                    boot[lab]={k:[] for k in keys}; pp0=audit(preps,.10)
                    ppoints[lab]=dict(zip(keys,pp0))
                    for mult in C:
                        a=audit(preps,.10,mult)
                        for k,z in zip(keys,a):boot[lab][k].append(z)
                    for k,z in boot[lab].items():boot[lab][k]=np.asarray(z)
            print('Repeat',rep,'policy summaries',name,flush=True)
        for k in ['auc','brier','district_mae','weighted_mae']:
            # HGB minus geographic rate benchmark, on pooled OOF predictions.
            boot_rows.append((rep,k,'HGB − geography',ppoints['HGB'][k]-ppoints['Region × residence'][k],boot['HGB'][k]-boot['Region × residence'][k]))
        for k in keys:
            for aa,bb,label in [('HGB | National','Region × residence | National','HGB national − geography'),('HGB | Equal share by residence','HGB | National','HGB equal share − national')]:
                boot_rows.append((rep,k,label,ppoints[aa][k]-ppoints[bb][k],boot[aa][k]-boot[bb][k]))
        for name,rows in [('audit_budget_comparison',audit_rows),('district_prevalence_comparison',district_rows),('district_prevalence_summary',summary_rows),('pooled_oof_metrics',pooled_rows)]:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
        # The same district draws for every repeat are averaged before quantiles.
        ci=[]
        for metric,label in sorted(set((x[1],x[2]) for x in boot_rows)):
            sel=[x for x in boot_rows if x[1:3]==(metric,label)]; draws=np.mean([x[4] for x in sel],axis=0);pt=np.mean([x[3] for x in sel])
            ci.append(dict(repeats=len(sel),contrast=label,metric=metric,point=pt,lower=np.quantile(draws,.025),upper=np.quantile(draws,.975),bootstrap_draws=len(C)))
        pd.DataFrame(ci).to_csv(out/'paired_district_bootstrap.csv',index=False)
        print('Completed paired district bootstrap for',rep,'repeat(s)',flush=True)
    print('All 12 archived district HGB AUCs verified, 12 random folds fit, all new comparisons complete.',flush=True)

if __name__=='__main__':main()
