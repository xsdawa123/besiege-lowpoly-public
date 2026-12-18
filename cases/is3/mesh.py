# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from pathlib import Path
import numpy as np,json,sys
import os
sys.path.insert(0, os.environ.get('LPBENCH_TOOLS', str(Path(__file__).resolve().parents[2]/'tools')))
a=np.load('input/mesh.npz');v=a['v'];f=a['f'];o=a['offsets'];t=v[f];c=t.mean(1);g=np.repeat(np.arange(len(o)-1),np.diff(o))
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=1),encoding='utf8')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def fmt(x,k=100):return ' '.join(','.join(map(str,r)) for r in np.rint(np.atleast_2d(x)*k).astype(int))
def pts(i):return t[o[i]:o[i+1]].reshape(-1,3)
if __name__=='__main__':
 from autoview import frame
 print(frame(t))
 for i,l in enumerate(Path('input/bounds.txt').read_text(encoding='utf8').splitlines()):
  q=pts(i);n=l.split()[1][8:].rsplit('_',2)[0]
  print(i,n,fmt([q.min(0),q.max(0)]))
