# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
import sys,json,subprocess,hashlib,shutil
from pathlib import Path
import numpy as np,trimesh as t
from scipy.spatial import cKDTree
from logbook import log
import os
B=Path(os.environ.get('BLENDER') or 'D:/steam/steam1/steamapps/common/Blender/blender.exe')
def save(path,m):np.savez(path,v=m.vertices,f=m.faces)
def score(d,source,target,mode,regions):
 d.mkdir(parents=True,exist_ok=True)
 np.save(d/'bbox.npy',source.bounds)
 save(d/'original.npz',source);save(d/'model.npz',target)
 subprocess.run([str(B),'-b','--factory-startup','--python-exit-code','2','-P',str(Path(__file__).with_name('probe.py')),'--',str(d),mode],check=True)
 data=np.load(d/(mode+'.npz'));step=float(data['step'])
 a,b=[data[k] for k in ['original','model']]
 da=cKDTree(b).query(a,workers=4)[0];db=cKDTree(a).query(b,workers=4)[0]
 ious=[]
 for k in range(int(data['count'])):
  p,q=data['original'+str(k)],data['model'+str(k)];ious.append(float(np.unpackbits(p&q).sum()/np.unpackbits(p|q).sum()))
 result={'step':step,'views':ious,'metrics':{}}
 for label,(lo,hi) in dict(all=[[-1e9]*3,[1e9]*3],**regions).items():
  errs=[z[((p>=lo)&(p<=hi)).all(1)] for p,z in [(a,da),(b,db)]]
  if min(map(len,errs))<10:raise ValueError('Insufficient samples '+label)
  result['metrics'][label]=[float(np.mean([e.mean() for e in errs])),float(np.mean([np.quantile(e,.95) for e in errs]))]
 (d/(mode+'.json')).write_text(json.dumps(result,indent=2))
 print(mode,round(min(ious),4),{k:np.round(v,4).tolist() for k,v in result['metrics'].items()})
 return result
def compare(a,b):
 step=a['step'];bad=[]
 if min(b['views'])<min(a['views'])-.02:bad.append('outline')
 for k,ref in a['metrics'].items():
  tol=np.array(ref)*([1.1,1.1] if k=='all' else [1.15,1.2])+step*np.array([.15,.15] if k=='all' else [.2,.5])
  for j,val in enumerate(b['metrics'][k]):
   if val>tol[j]:bad.append(k+[' mean',' p95'][j])
 return bad
if __name__=='__main__':
 src,model,folder,mode,config=sys.argv[1:6]
 d=Path(folder);a=np.load(src);source=t.Trimesh(a['v'],a['f'],process=False)
 target=t.load(model,force='mesh',process=False)
 sc=score(d,source,target,mode,json.loads(Path(config).read_text(encoding='utf-8-sig')))
 bad=None if len(sys.argv)<7 else compare(json.loads(Path(sys.argv[6]).read_text()),sc)
 (d/(mode+'_issues.json')).write_text(json.dumps(bad))
 log(f'{model} → {folder}/{mode}.json。平均距离与 P95 为 {np.round(sc["metrics"]["all"],5)}，最低轮廓重合度 {min(sc["views"]):.4f}。'+('超限 '+str(bad) if len(sys.argv)>6 else '仅建立对照。'))
 print('NOT COMPARED: no reference' if bad is None else ('flags '+str(bad)))
