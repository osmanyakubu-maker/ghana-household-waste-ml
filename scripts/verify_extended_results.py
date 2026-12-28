"""Verify the extended manuscript's archived aggregate results; no microdata required."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--results',default='aggregate_results/extended');ap.add_argument('--original',default='aggregate_results/primary')
    a=ap.parse_args();r=Path(a.results)
    f=pd.read_csv(r/'split_and_baseline_metrics.csv')
    h=f.query("design=='District' and model=='HGB'").sort_values(['repeat','fold'])
    o=pd.read_csv(Path(a.original)/'repeated_model_metrics.csv').query("model=='Histogram gradient boosting'").sort_values(['repeat','fold'])
    assert len(h)==len(o)==12 and len(f.query("design=='Random household'"))==12
    assert np.allclose(h.roc_auc,o.roc_auc,rtol=0,atol=1e-10)
    assert all(h.groupby('repeat').n_test.sum()==835697)
    d=pd.read_csv(r/'district_prevalence_comparison.csv')
    assert d.district.nunique()==261 and d.region.nunique()==16
    assert (d.groupby(['repeat','model']).size()==261).all()
    s=pd.read_csv(r/'district_prevalence_summary.csv').groupby('model').mean(numeric_only=True)
    a=pd.read_csv(r/'audit_budget_comparison.csv')
    assert len(a)==72
    b=a.query('budget==0.10').groupby(['model','allocation']).mean(numeric_only=True)
    c=pd.read_csv(r/'paired_district_bootstrap.csv').set_index(['contrast','metric'])
    assert (c.repeats==3).all() and (c.bootstrap_draws==500).all()
    rc=pd.read_csv(r/'regional_recalibration.csv');assert rc.region.nunique()==16
    rr=rc.groupby('method').mean(numeric_only=True)
    rc_boot=pd.read_csv(r/'paired_region_recalibration_bootstrap.csv');assert (rc_boot.bootstrap_draws==5000).all()
    de=pd.read_csv(r/'district_error_comparison.csv')
    assert (de.mae_reduction>0).sum()==184
    rf=pd.read_csv(r/'region_district_error_by_repeat.csv').groupby(['region','model']).mae.mean().unstack()
    assert (rf['HGB']<rf['Region × residence']).sum()==14
    checks={
        'HGB mean district-fold AUC':(h.roc_auc.mean(),.8737476384),
        'Geographic mean district-fold AUC':(f.query("design=='District' and model=='Region × residence'").roc_auc.mean(),.828194),
        'Random household HGB fold AUC':(f.query("design=='Random household'").roc_auc.mean(),.879305),
        'HGB district MAE':(s.loc['HGB','mae'],.06721064),
        'Geographic district MAE':(s.loc['Region × residence','mae'],.09166389),
        'Paired HGB minus geographic district MAE':(c.loc[('HGB − geography','district_mae'),'point'],-.02445325),
        'Paired district MAE lower limit':(c.loc[('HGB − geography','district_mae'),'lower'],-.02932727),
        'Paired district MAE upper limit':(c.loc[('HGB − geography','district_mae'),'upper'],-.01891455),
        'National HGB precision':(b.loc[('HGB','National'),'precision'],.98818582),
        'National geographic precision':(b.loc[('Region × residence','National'),'precision'],.97284804),
        'Equal-share HGB precision':(b.loc[('HGB','Equal share by residence'),'precision'],.91497072),
        'Equal-share urban recall':(b.loc[('HGB','Equal share by residence'),'urban_gap_recall'],.17784841),
        'National HGB urban recall':(b.loc[('HGB','National'),'urban_gap_recall'],0.),
        'Regional ECE unadapted':(rr.loc['Unadapted','ece'],.057153),
        'Regional ECE logistic':(rr.loc['Logistic recalibration','ece'],.013653),
    }
    for name,(observed,target) in checks.items():
        assert abs(observed-target)<5e-6,(name,observed,target)
        print(f'PASS {name}: {observed:.6f}')
    for p in sorted(r.glob('*.csv')):
        n=pd.read_csv(p).select_dtypes('number').to_numpy()
        assert np.isfinite(n).all(),p
    print('PASS 12 exact archived fold AUCs; three repeats; 261 districts; 16 regions; 500 paired district resamples; 5000 regional resamples; aggregate tables finite.')
if __name__=='__main__':main()
