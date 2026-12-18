# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from pathlib import Path
import sys,subprocess,json
import numpy as np,trimesh as tr
from evaluate import B
from logbook import log
def local(src,model,split,folder):
 d=Path(folder);d.mkdir(parents=True,exist_ok=True)
 a=np.load(src);v=a['v'];f=a['f'];o=a['offsets']
 sc=tr.load(model,force='scene')
 parts=[sc.geometry[sc.graph[k][1]].copy().apply_transform(sc.graph[k][0]) for k in sorted(sc.graph.nodes_geometry)]
 for tag,raw,subset in [('lower',np.vstack((f[:o[58]],f[o[79]:])),parts[:split]),('upper',f[o[58]:o[79]],parts[split:])]:
  m=tr.util.concatenate(subset);np.savez(d/(tag+'.npz'),ov=v,of=raw,mv=m.vertices,mf=m.faces)
 subprocess.run([str(B),'-b','--factory-startup','--python-exit-code','2','-P',str(Path(__file__).with_name('scan.py')),'--',str(d)],check=True)
 report=json.loads((d/'local.json').read_text())
 log(f'{model} 独立分组检测完成。详见 {d}/local.json。')
 return report
if __name__=='__main__':local(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4])
