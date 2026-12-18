# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from mathutils.bvhtree import BVHTree
from pathlib import Path
import numpy as np,sys,json
d=Path(sys.argv[-1]);result={}
for which in ['lower','upper']:
 a=np.load(d/(which+'.npz'))
 trees=[BVHTree.FromPolygons(a[k+'v'].tolist(),a[k+'f'].tolist(),all_triangles=True) for k in 'om']
 for side in [-1,1]:
  def height(x,z,up=False):
   vals=[]
   for tree in trees:
    p=tree.ray_cast((float(x*side),-5 if up else 7,float(z)),(0,1 if up else -1,0))[0]
    vals.append(p[1] if p else np.nan)
   return vals
  def test(label,l,r,b,t,up=False):
   hits=np.array([height(x,z,up) for x in np.arange(l,r,.0097) for z in np.arange(b,t,.0097)])
   v=np.isfinite(hits);err=np.abs(hits[:,1]-hits[:,0])
   result[label+str(side)]={'mean':float(np.nanmean(err)),'p95':float(np.nanquantile(err,.95)),'miss':float((v[:,0]&~v[:,1]).sum()/v[:,0].sum()),'extra':float((~v[:,0]&v[:,1]).sum()/v[:,0].sum())}
  if which=='upper':
   test('bottom',.417,1.26,1.926,2.357,True)
   test('side',.94,1.45,-.3,1.91,True)
   test('shelf',.96,1.39,.34,1.94)
   test('roof',.9,1.367,.02,1.09)
   for j,z in enumerate([1.39,1.52,1.68]):
    center=1.119-(z-1.39)*.13
    row=np.array([height(center+x,z) for x in np.linspace(-.11,.11,41)])
    # A simple ramp cannot pass. Both flanks must rise above the same interior point.
    x=np.arange(len(row))
    dep=[]
    for profile in row.T:
     l=np.nanmedian(profile[:6]);r=np.nanmedian(profile[-6:])
     detrended=profile-(l+(r-l)*(x-2)/36.)
     k=np.nanargmin(detrended[9:32])+9
     dep.append(float(min(-detrended[k],l-profile[k],r-profile[k])))
    result[f'groove{side}_{j}']=dep
  else:
   test('deck',.05,1.545,1.32,3.366)
   test('wing',.98,1.55,2.415,3.57)
(d/'local.json').write_text(json.dumps(result,indent=2,allow_nan=False))
for k,v in result.items():print(k,np.round(v if type(v)==list else list(v.values()),4))
