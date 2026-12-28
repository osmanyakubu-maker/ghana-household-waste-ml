"""Extract topology and a documented census-to-ADM2 crosswalk from supplied Ghana ZIP.
Run with Python with GDAL/OGR, linked to GEOS. No external geocoding."""
import argparse,csv,re,json,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from osgeo import ogr,osr,gdal
ogr.UseExceptions()
ap=argparse.ArgumentParser();ap.add_argument('--boundary-zip',required=True);ap.add_argument('--district-results',required=True);ap.add_argument('--output',required=True)
a=ap.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
path=Path(a.boundary_zip).resolve();base='/vsizip/'+str(path)+'/'
def getlayer(name):
 ds=ogr.Open(base+name+'.shp');assert ds
 return ds,ds.GetLayer()
def norm(s):
 s=re.sub(r'\([^)]*\)','',s.lower())
 return re.sub(r'[^a-z0-9]','',re.sub(r'\b(municipal|metropolitan|metropolis|municipality|district|assembly|metro|area)\b','',s))
def reg(s):
 return 'northeast' if norm(s)=='northerneast' else norm(s)
# Explicit one-to-one aliases (shape name spelling/historical identity), with two
# mutually necessary corrections for the historical Afram Plains nomenclature.
alias={
'Abura Asebu Kwamankese':'GHA.002.001',
'Adentan Municipal':'GHA.004.003',
'Agortime-Ziope':'GHA.016.003',
'Ajumako Enyan Essiam':'GHA.002.004',
'Akrofuom':'GHA.001.037',
'Akwapim North Municipal':'GHA.003.020',
'Akwapim South Municipal':'GHA.003.001',
'Akyemansa':'GHA.003.002',
'Asene Manso Akroso':'GHA.003.022',
'Asikuma Odoben Brakwa':'GHA.002.005',
'Awutu Senya':'GHA.002.008',
'Bibiani Anhwiaso Bekwai Municipal':'GHA.008.007',
'Bolgatanga East':'GHA.005.015',
'Bosomtwi':'GHA.001.012',
'Central Gonja':'GHA.013.002',
'Daffiama Bussie Issa':'GHA.006.001',
'Denkyembuor':'GHA.003.006',
'Dormaa Central Municipal':'GHA.010.003',
'East Mamprusi Municipal':'GHA.012.003',
'Gushegu Municipal':'GHA.014.001',
'Juaboso':'GHA.008.005',
'Kasena Nankana Municipal':'GHA.005.007',
'Komenda Edina Eguafo Abirem Municipal':'GHA.002.013',
'Kumbungu':'GHA.014.004',
'Kwabre East':'GHA.001.014',
'Lower Manya Krobo Municipal':'GHA.003.013',
'Okaikoi North Municipal':'GHA.004.021',
'Prestea/Huni Valley Municipal':'GHA.007.006',
'Sagnarigu Municipal':'GHA.014.009',
'Sawla Tuna Kalba':'GHA.013.004',
'Sekyere Kumawu':'GHA.001.018', # GH0241 / capital Kumawu
'Sekyere Afram Plains':'GHA.001.019', # GH0238 / northern, 3526.7 km2
'Sekyere South':'GHA.001.001',
'Tamale Metropolitan Area (TMA)':'GHA.014.010',
'Tatale Sanguli':'GHA.014.011',
'Twifo Heman Lower Denkyira':'GHA.002.016',
'Upper Manya Krobo':'GHA.003.016',
'Guan':'GHA.016.009', # combined Hohoe–Guan; not separate geometry
}
ds,layer=getlayer('gha_admin2');ds2,caplayer=getlayer('gha_admincapitals')
capnames=defaultdict(set);capitals=defaultdict(set)
for f in caplayer:
 capnames[f['adm2_pcode']].add(f['adm2_name']);capitals[f['adm2_pcode']].add(f['name'])
shape={}
for f in layer:
 p=dict(f.items());shape[p['adm2_pcode']]=(p,f.GetGeometryRef().Clone())
assert len(shape)==260
keys=defaultdict(list)
for code,(p,g) in shape.items():keys[(reg(p['adm1_name']),norm(p['adm2_name']))].append(code)
rows=list(csv.DictReader(open(a.district_results)))
assert len(rows)==261
cross=[]
for r in rows:
 name,region=r['district'],r['region']
 if name in alias:code=alias[name];basis='documented alias / name reconciliation'
 else:
  matches=keys[(reg(region),norm(name))];assert len(matches)==1,(name,region,matches)
  code=matches[0];basis='normalized district and region name'
 p,g=shape[code];assert name=='Guan' or reg(region)==reg(p['adm1_name']),(name,region,p)
 caps='; '.join(sorted(capnames[p['adm2_srcid']]))
 if any(norm(x)==norm(name) for x in capnames[p['adm2_srcid']]):basis+='; source-ID / capital-layer name corroboration'
 if name=='Sekyere Afram Plains':basis+='; northern polygon area agrees with GSS 2010 district report'
 if name=='Guan':basis='documented former Hohoe area; merge only for mapping and spatial diagnostics'
 if name=='Hohoe Municipal':basis+='; combined with Guan only for spatial diagnostics'
 cross.append(dict(census_district=name,census_region=region,adm2_pcode=code,boundary_name=p['adm2_name'],boundary_region=p['adm1_name'],boundary_srcid=p['adm2_srcid'],capital_layer_names=caps,capital_layer_localities='; '.join(sorted(capitals[p['adm2_srcid']])),area_sqkm=p['area_sqkm'],match_basis=basis))
count=Counter(r['adm2_pcode'] for r in cross);assert len(count)==260 and sorted(count.values())==[1]*259+[2];assert count['GHA.016.009']==2
with open(out/'district_boundary_crosswalk.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=cross[0].keys());w.writeheader();w.writerows(cross)
# Use a single projected CRS (WGS84 UTM zone 30N) for topology and map.
# Repairs only when OGR/GEOS identifies invalid polygons; topology QA reported.
src=layer.GetSpatialRef().Clone();dst=osr.SpatialReference();dst.ImportFromEPSG(32630)
src.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER);dst.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
transform=osr.CoordinateTransformation(src,dst)
polys={};repairs=[]
for code,(p,g) in sorted(shape.items()):
 g.Transform(transform)
 if not g.IsValid():
  repairs.append(code);g=g.MakeValid()
 assert g.IsValid() and g.GetArea()>0,(code,g.GetGeometryName())
 polys[code]=g
features=[{'type':'Feature','properties':{'adm2_pcode':code,'boundary_name':shape[code][0]['adm2_name']},'geometry':json.loads(g.ExportToJson())} for code,g in polys.items()]
# Intermediate projected GeoJSON geometry for rendering; not an RFC7946 exchange file.
(out/'projected_polygons.json').write_text(json.dumps({'crs':'EPSG:32630','features':features}))
edges=[];overlaps=[];codes=list(polys);bound={k:g.Boundary() for k,g in polys.items()}
env={k:g.GetEnvelope() for k,g in polys.items()}
for i,code in enumerate(codes):
 x0,x1,y0,y1=env[code]
 for k in codes[i+1:]:
  u0,u1,v0,v1=env[k]
  if x1<u0 or u1<x0 or y1<v0 or v1<y0:continue
  if not polys[code].Intersects(polys[k]):continue
  bg=bound[code].Intersection(bound[k])
  # Length() works on geometry collections via explicit line recursion.
  def length(g):
   if g.GetGeometryName() in ('LINESTRING','LINEARRING','MULTILINESTRING'):return g.Length()
   if g.GetGeometryName()=='GEOMETRYCOLLECTION':return sum(length(g.GetGeometryRef(j)) for j in range(g.GetGeometryCount()))
   return 0.0
  shared=length(bg);inter=polys[code].Intersection(polys[k]);ar=inter.GetArea()
  if ar>1:overlaps.append((code,k,ar))
  if not bg.IsEmpty():edges.append(dict(adm2_a=code,adm2_b=k,shared_boundary_m=shared,rook=int(shared>=1),queen=1))
with open(out/'spatial_adjacency.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=edges[0].keys());w.writeheader();w.writerows(edges)
metadata=dict(source_filename=path.name,source_sha256=hashlib.file_digest(open(path,'rb'),'sha256').hexdigest(),census_districts=len(rows),boundary_units=len(shape),combined_code='GHA.016.009',crs='EPSG:32630',geometry_repairs=repairs,overlaps_over_1_sq_m=overlaps,rook_edges=sum(x['rook'] for x in edges),queen_edges=len(edges),gdal_version=gdal.VersionInfo('--version'),geos_version=f'{ogr.GetGEOSVersionMajor()}.{ogr.GetGEOSVersionMinor()}.{ogr.GetGEOSVersionMicro()}')
(out/'spatial_geometry_qa.json').write_text(json.dumps(metadata,indent=2))
print(json.dumps(metadata,indent=2))
