# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Render each assembly in the parent frame. Refit projection and views to the member mesh."""
import argparse,sys,subprocess
from pathlib import Path
import numpy as np, trimesh as tr
from parts import partition,read,write,digest
from autoview import frame
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('project',type=Path)
 ap.add_argument('model',type=Path)
 ap.add_argument('out',type=Path)
 ap.add_argument('--seed',default='assembly')
 args=ap.parse_args()
 d=args.project;dest=args.out;dest.mkdir(exist_ok=False,parents=True)
 a=np.load(d/'input/mesh.npz');v=a['v'];f=a['f']
 axes,warn=frame(v[f],read(d/'frame.json') if (d/'frame.json').exists() else None)
 parent=dest/'frame.json'
 write(parent,dict(front=axes[2].tolist(),up=axes[1].tolist()))
 rows,ids=partition(d/'inventory',d/'plan.json')
 layers=read(d/'layers.json')
 if sorted(i for b in layers.values() for i in b)!=list(range(len(rows))):raise ValueError('incomplete part coverage')
 scene=tr.load(args.model,force='scene',process=False)
 actual=set(scene.graph.nodes_geometry);seen=set()
 report={'model':digest(args.model),'warnings':warn,'layers':{}}
 for j,(k,group) in enumerate(layers.items()):
  nodes={n for i in group for n in rows[i]['units']}
  if not nodes or not nodes<=actual or nodes&seen:raise ValueError('Invalid layer '+k)
  seen.update(nodes)
  sel=np.isin(ids,group);q,z=np.unique(f[sel].flatten(),return_inverse=True)
  path=dest/str(j);path.mkdir();src=path/'source.npz'
  np.savez(src,v=v[q],f=z.reshape(-1,3))
  candidate=tr.Scene()
  for n in sorted(nodes):
   M,geo=scene.graph[n]
   candidate.add_geometry(scene.geometry[geo].copy().apply_transform(M),node_name=n,geom_name=n)
  file=path/'model.glb';candidate.export(str(file))
  subprocess.run([sys.executable,str(Path(__file__).with_name('cameras.py')),str(src),str(path/'views'),'--frame',str(parent),'--seed',args.seed+str(j),'--model',str(file)],check=True)
  cam=read(path/'views/cameras.json')
  if not np.allclose(cam['axes'],axes):raise ValueError('Frame mismatch')
  report['layers'][k]=dict(index=j,nodes=len(nodes),faces=int(sel.sum()),max_extent=max(a['extent'] for a in cam['shots']))
 if actual!=seen:raise ValueError('Unmapped nodes')
 write(dest/'layers-check.json',report)
 print(report)
if __name__=='__main__':main()
