# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Fit a measured mesh independently of an LPBench baseline."""
import argparse
from pathlib import Path
import trimesh as tr
from .codec import dump,entry,write_records,sample
from .auto import choose

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mesh',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--factor',type=float,default=2.5)
    ap.add_argument('--budget',type=int,default=150)
    ap.add_argument('--tolerance',type=float,default=.028)
    a=ap.parse_args()
    if a.factor<=0 or a.budget<1 or not 0<a.tolerance<.1:ap.error('bad scale, budget or tolerance')
    from .tracks import track
    scene=tr.load(a.mesh,force='scene')
    if any(track(s) for s in [a.mesh.stem,*scene.geometry,*scene.graph.nodes_geometry]):
        ap.error('track detected, use explicit straight sections in LPBench')
    mesh=scene.to_geometry().apply_scale(a.factor)
    pairs,stats=choose(mesh,a.tolerance,a.budget)
    path=a.output;path.mkdir(parents=True,exist_ok=False)
    scene=tr.Scene();records={};labels=[]
    for i,(sp,k) in enumerate(pairs):
        key='part_%03d'%i
        scene.add_geometry(sample(sp,a.factor),node_name=key,geom_name=key)
        records[key]=entry(sp,k,[])
        labels.append(dict(node=key,layer='body',zone='auto',kind=k,color=0))
    scene.export(path/'all.glb')
    drift=write_records(path,records,a.factor)
    dump(path/'units.json',labels)
    dump(path/'report.json',dict(count=len(pairs),groups=stats,xml_error=drift))
    print(len(pairs),'skins',stats)
if __name__=='__main__':main()
