"""Recompute deterministic checks and Moran I directly from archived aggregate tables."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--spatial',default='aggregate_results/spatial');p.add_argument('--extended',default='aggregate_results/extended')
a=p.parse_args();s=Path(a.spatial);e=Path(a.extended)
c=pd.read_csv(s/'district_boundary_crosswalk.csv');assert len(c)==261 and c.census_district.nunique()==261
assert len(c.adm2_pcode.unique())==260
assert c.adm2_pcode.value_counts().value_counts().to_dict()=={1:259,2:1}
assert set(c[c.adm2_pcode=='GHA.016.009'].census_district)=={'Hohoe Municipal','Guan'}
assert c.set_index('census_district').loc['Sekyere Kumawu','boundary_srcid']=='GH0241'
assert c.set_index('census_district').loc['Sekyere Afram Plains','boundary_srcid']=='GH0238'
v=pd.read_csv(s/'mapped_area_predictions_by_repeat.csv')
d=pd.read_csv(e/'district_prevalence_comparison.csv')
assert len(v)==260*3*2;assert len(v.groupby(['repeat','model']))==6
d=d[d.model.isin(v.model.unique())].merge(c[['census_district','adm2_pcode']],left_on='district',right_on='census_district',validate='many_to_one')
for (rep,model,code),g in d.groupby(['repeat','model','adm2_pcode']):
 z=v[(v.repeat==rep)&(v.model==model)&(v.adm2_pcode==code)].iloc[0]
 assert np.isclose(z.observed,np.average(g.observed,weights=g.weight),rtol=0,atol=1e-12)
 assert np.isclose(z.predicted,np.average(g.predicted,weights=g.weight),rtol=0,atol=1e-12)
 assert np.isclose(z.weight,g.weight.sum(),rtol=0,atol=1e-7)
 assert np.isclose(z.signed_error,z.predicted-z.observed,atol=1e-12)
m=pd.read_csv(s/'mapped_area_mean_predictions.csv')
assert np.allclose(m.sort_values(['adm2_pcode','model']).signed_error,
 v.groupby(['adm2_pcode','model']).signed_error.mean().to_numpy(),atol=1e-12)
edges=pd.read_csv(s/'spatial_adjacency.csv')
assert len(edges)==707 and edges.rook.sum()==701 and edges.queen.sum()==707
assert (edges.adm2_a<edges.adm2_b).all()
assert not edges[['adm2_a','adm2_b']].duplicated().any()
r=pd.read_csv(s/'spatial_moran_results.csv',dtype={'repeat':str});assert len(r)==32
for x in r.itertuples():
 ids=sorted(c.adm2_pcode.unique())
 if x.area_set!='All mapped areas':ids.remove('GHA.016.009')
 n=len(ids);assert n==x.n
 ix={z:i for i,z in enumerate(ids)};A=np.zeros((n,n))
 for z in edges[edges[x.neighbours]==1].itertuples():
  if z.adm2_a in ix and z.adm2_b in ix:
   i,j=ix[z.adm2_a],ix[z.adm2_b];A[i,j]=A[j,i]=1
 assert A.sum()==2*x.edges
 assert (A.sum(1)>0).all()
 W=A/A.sum(1)[:,None]
 y=(m[m.model==x.model] if x.repeat=='Mean of 3' else v[(v.model==x.model)&(v.repeat==int(x.repeat))]).set_index('adm2_pcode').loc[ids,'signed_error'].to_numpy()
 z=y-y.mean();I=z@W@z/(z@z)
 assert abs(I-x.moran_I)<1e-12
 assert x.p_permutation_two_sided==.0001 and x.permutations==9999
for model,t in [('HGB',.308506),('Region × residence',.367659)]:
 x=r[(r.neighbours=='rook')&(r.area_set=='All mapped areas')&(r.model==model)&(r.repeat=='Mean of 3')].iloc[0];assert abs(x.moran_I-t)<1e-6
 print('PASS primary Moran I',model,x.moran_I)
b=pd.read_csv(s/'region_cluster_mae_sensitivity.csv')
assert np.allclose(b[['reduction_pp','percentile_low_pp','percentile_high_pp']].to_numpy(),[[2.445325,1.230631,3.571845],[2.956547,1.693013,3.949268]],atol=1e-6)
assert (b.bootstrap_draws==5000).all() and (b.regions==16).all()
q=json.loads((s/'spatial_geometry_qa.json').read_text())
assert q['source_sha256']=='bd4e8d85702a67b3d6adfffec6d3367acac489af5900aa2ad091549f941927f4'
assert not q['geometry_repairs'] and not q['overlaps_over_1_sq_m']
print('PASS 261-to-260 crosswalk; all 1560 weighted model/repeat mapped values; 701 rook and 707 queen links; independent Moran computation for all 32 tests; region-cluster intervals; boundary checksum and geometry QA.')
