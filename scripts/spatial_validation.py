"""District-area aggregation, permutation Moran I, uncertainty sensitivity, choropleth.
Uses aggregate OOF district results, not household microdata. No new fitting."""
import argparse,json,math
from pathlib import Path
import numpy as np,pandas as pd
from scipy.sparse import csr_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, Patch
from matplotlib.colors import TwoSlopeNorm, Normalize
from matplotlib import cm
ap=argparse.ArgumentParser();ap.add_argument('--district-results',required=True);ap.add_argument('--topology',required=True);ap.add_argument('--figures',required=True);ap.add_argument('--output',required=True);ap.add_argument('--permutations',type=int,default=9999)
a=ap.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True);top=Path(a.topology);figdir=Path(a.figures);figdir.mkdir(parents=True,exist_ok=True)
cw=pd.read_csv(top/'district_boundary_crosswalk.csv')
d=pd.read_csv(a.district_results)
models=['HGB','Region × residence']
d=d[d.model.isin(models)].merge(cw[['census_district','census_region','adm2_pcode']],left_on=['district','region'],right_on=['census_district','census_region'],validate='many_to_one')
assert len(d)==261*3*2
assert (d.groupby(['repeat','model']).size()==261).all()
d['observed_weighted']=d.observed*d.weight;d['predicted_weighted']=d.predicted*d.weight
u=d.groupby(['adm2_pcode','model','repeat'],as_index=False).agg(weight=('weight','sum'),observed_weighted=('observed_weighted','sum'),predicted_weighted=('predicted_weighted','sum'),census_districts=('district','size'))
u['observed']=u.observed_weighted/u.weight;u['predicted']=u.predicted_weighted/u.weight;u['signed_error']=u.predicted-u.observed
u=u.drop(columns=['observed_weighted','predicted_weighted']);assert len(u)==260*2*3
assert np.allclose(u.groupby(['repeat','model']).weight.sum(),d.groupby(['repeat','model']).weight.sum())
u.to_csv(out/'mapped_area_predictions_by_repeat.csv',index=False)
v=u.groupby(['adm2_pcode','model'],as_index=False).agg(weight=('weight','mean'),observed=('observed','mean'),predicted=('predicted','mean'),signed_error=('signed_error','mean'),census_districts=('census_districts','first'))
v.to_csv(out/'mapped_area_mean_predictions.csv',index=False)
edges=pd.read_csv(top/'spatial_adjacency.csv')
codes=sorted(v.adm2_pcode.unique());records=[]
def calc(Z,W,s0):
 return len(Z)/s0*np.sum(Z*(W@Z))/np.dot(Z,Z)
for contig,omit in [('rook',False),('queen',False),('rook',True),('queen',True)]:
 ids=[c for c in codes if not (omit and c=='GHA.016.009')];ix={k:i for i,k in enumerate(ids)}
 ee=edges[(edges[contig]==1)&edges.adm2_a.isin(ids)&edges.adm2_b.isin(ids)]
 i=np.array([ix[c] for c in ee.adm2_a],int);j=np.array([ix[c] for c in ee.adm2_b],int)
 A=csr_matrix((np.ones(2*len(i)),(np.r_[i,j],np.r_[j,i])),shape=(len(ids),len(ids)))
 degree=np.asarray(A.sum(axis=1)).ravel();islands=[ids[k] for k in np.where(degree==0)[0]]
 assert not islands,(contig,omit,islands)
 W=A.multiply(1/degree[:,None]).tocsr();s0=W.sum();expected=-1/(len(ids)-1)
 # Independently permute areal labels, using identical permutations for both model residual vectors.
 rng=np.random.default_rng(20261228);perms=np.array([rng.permutation(len(ids)) for _ in range(a.permutations)])
 for model in models:
  for rep in ['Mean of 3','1','2','3']:
   if rep=='Mean of 3':sub=v[v.model==model]
   else:sub=u[(u.model==model)&(u.repeat==int(rep))]
   y=sub.set_index('adm2_pcode').loc[ids,'signed_error'].to_numpy()
   z=y-y.mean();I=calc(z,W,s0)
   zp=z[perms];randomI=len(ids)/s0*np.sum(zp*(W@zp.T).T,axis=1)/np.dot(z,z)
   p=(1+np.count_nonzero(np.abs(randomI-expected)>=abs(I-expected)))/(a.permutations+1)
   records.append(dict(neighbours=contig,area_set='Exclude Hohoe–Guan' if omit else 'All mapped areas',n=len(ids),edges=len(i),islands=len(islands),min_degree=int(degree.min()),max_degree=int(degree.max()),mean_degree=float(degree.mean()),model=model,repeat=rep,moran_I=I,expected_I=expected,p_permutation_two_sided=p,permutations=a.permutations,seed=20261228))
res=pd.DataFrame(records)
res.to_csv(out/'spatial_moran_results.csv',index=False)
print(res[res.repeat=='Mean of 3'].to_string(index=False))
print('Moran per-repeat ranges (primary)',res[(res.repeat!='Mean of 3')&(res.neighbours=='rook')&(res.area_set=='All mapped areas')].groupby('model').moran_I.agg(['min','max']))
print('Hohoe–Guan',v[v.adm2_pcode=='GHA.016.009'].to_string(index=False))
# Sensitivity to broader dependence: paired region-cluster resampling of census
# district absolute errors, not the harmonized areas; all 16 regions, 5000 draws.
# The district errors already condition on fixed OOF models. Regions are not
# guaranteed independent and may be internally heterogeneous.
d["abs_error"]=abs(d.predicted-d.observed)
pair=d.pivot(index=["repeat","district","region","weight"],columns="model",values="abs_error").reset_index()
pair["reduction"]=pair["Region × residence"]-pair["HGB"]
# Three repeats equally weighted; district counts and household weights stay constant across repeats.
q=pair.groupby(["district","region","weight"],as_index=False).reduction.mean()
q["weighted_reduction"]=q.reduction*q.weight
rs=q.groupby("region",as_index=False).agg(n=("district","size"),r=("reduction","sum"),weight=("weight","sum"),wr=("weighted_reduction","sum"))
assert len(rs)==16 and rs.n.sum()==261
rg=np.random.default_rng(20261228);mult=rg.multinomial(16,np.repeat(1/16,16),size=5000)
sensitivity=[]
for name,num,den in [("Equal-district MAE reduction","r","n"),("Household-weighted district MAE reduction","wr","weight")]:
 vals=(mult@rs[num].to_numpy())/(mult@rs[den].to_numpy())*100
 sensitivity.append(dict(metric=name,reduction_pp=rs[num].sum()/rs[den].sum()*100,percentile_low_pp=np.quantile(vals,.025),percentile_high_pp=np.quantile(vals,.975),bootstrap_draws=5000,regions=16,seed=20261228))
pd.DataFrame(sensitivity).to_csv(out/"region_cluster_mae_sensitivity.csv",index=False)
print(pd.DataFrame(sensitivity).to_string(index=False))

# Publication map: projected source polygon rings including holes, shared scale.
shapes=json.load(open(top/'projected_polygons.json'))['features']
def patch_list(g):
 typ=g['type'];co=g['coordinates'];p=co if typ=='MultiPolygon' else [co]
 assert typ in ('Polygon','MultiPolygon')
 result=[]
 for poly in p:
  verts=[];ops=[]
  for ring in poly:
   r=np.asarray(ring);verts.extend(r);ops.extend([MPath.MOVETO]+[MPath.LINETO]*(len(r)-2)+[MPath.CLOSEPOLY])
  result.append(PathPatch(MPath(np.array(verts),np.array(ops))))
 return result
mapdata=v.pivot(index='adm2_pcode',columns='model',values='signed_error')
maxabs=np.abs(mapdata.to_numpy()).max()*100;limit=math.ceil(maxabs/5)*5
# Distance / coordinate annotations in projected CRS; scale bar exact in projection.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'figure.dpi':120})
fig,axs=plt.subplots(1,2,figsize=(8.2,8.1),sharex=True,sharey=True)
cmap=plt.get_cmap('RdBu_r');norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
allxy=[]
for f in shapes:
 for p in patch_list(f['geometry']):allxy.extend(p.get_path().vertices)
ar=np.array(allxy);xmin,ymin=ar.min(axis=0);xmax,ymax=ar.max(axis=0)
for ax,model,lab in zip(axs,models,['A  HGB','B  Region × residence']):
 patches=[];val=[]
 for f in shapes:
  code=f['properties']['adm2_pcode'];ps=patch_list(f['geometry']);patches+=ps;val+=[100*mapdata.loc[code,model]]*len(ps)
 coll=PatchCollection(patches,cmap=cmap,norm=norm,linewidth=.27,edgecolor='#484848',antialiased=True);coll.set_array(np.array(val));ax.add_collection(coll)
 for f in shapes:
  if f['properties']['adm2_pcode']=='GHA.016.009':
   for p in patch_list(f['geometry']):
    ax.add_patch(PathPatch(p.get_path(),fill=False,edgecolor='#141414',linewidth=1.0,hatch='////'))
 ax.set_xlim(xmin-20000,xmax+20000);ax.set_ylim(ymin-55000,ymax+18000);ax.set_aspect('equal');ax.axis('off');ax.text(.02,1.025,lab,transform=ax.transAxes,ha='left',va='bottom',fontweight='bold',fontsize=11)
 # Grid north (UTM), not geographic true north.
 ax.annotate('N',xy=(.93,.94),xytext=(.93,.87),xycoords='axes fraction',ha='center',va='center',fontsize=9,arrowprops=dict(arrowstyle='-|>',color='#333',lw=1))
 x=xmin+25000;y=ymin-26000
 ax.plot([x,x+100000],[y,y],color='#171717',lw=1.6,solid_capstyle='butt')
 ax.plot([x,x],[y-3000,y+3000],color='#171717',lw=1);ax.plot([x+100000,x+100000],[y-3000,y+3000],color='#171717',lw=1)
 ax.text(x+50000,y-9000,'100 km',ha='center',va='top',fontsize=8)
fig.subplots_adjust(left=.035,right=.965,top=.95,bottom=.17,wspace=.035)
cbax=fig.add_axes([.18,.104,.64,.023]);bar=fig.colorbar(cm.ScalarMappable(norm=norm,cmap=cmap),cax=cbax,orientation='horizontal',ticks=np.linspace(-limit,limit,5));bar.set_label('Predicted − observed collection-route prevalence (percentage points)',fontsize=9,labelpad=5);bar.ax.tick_params(labelsize=8)
fig.legend(handles=[Patch(facecolor='white',edgecolor='#141414',hatch='////',label='Hohoe–Guan combined area')],loc='lower center',bbox_to_anchor=(.5,.012),frameon=False,fontsize=9)
fig.savefig(figdir/'Figure_5_spatial_residual_maps.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'},facecolor='white')
fig.savefig(figdir/'Figure_5_spatial_residual_maps.png',dpi=300,facecolor='white')
