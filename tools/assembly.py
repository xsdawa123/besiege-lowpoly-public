# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Automatic gates on an exported scene. Nothing here reads a reference model."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np,trimesh as tr
from interfaces import read,run
from parts import partition,write
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check(project,model,out,budget,strict=True):
    cfg=project/'interfaces.json'; plan=project/'plan.json'
    layer=project/'layers.json'
    out.mkdir(exist_ok=False,parents=True)
    result={'sha256':sha(model),'flags':[],'windows':{}}
    fail=result['flags']
    rows,ids=partition(project/'inventory',plan)
    data=np.load(project/'input/mesh.npz')
    source=data['v'][data['f']]
    s=tr.load(model,force='scene',process=False)
    geo={}
    for n in sorted(s.graph.nodes_geometry):
        M,k=s.graph[n];m=s.geometry[k].copy().apply_transform(M)
        m.merge_vertices()
        if not m.is_volume:fail.append('invalid solid '+n)
        geo[n]=m
    result['count']=len(geo)
    if not 0<len(geo)<=budget:fail.append('budget')
    if set(geo)!={n for r in rows for n in r.get('units',[])}:fail.append('mapping')
    from hybridfit.tracks import verify
    try:result['straight_tracks']={k:len(v) for k,v in verify(project,rows,ids,geo,model).items()}
    except (ValueError,KeyError) as e:fail.append('track check '+str(e))
    if layer.exists():
        result['layers']=sha(layer)
        groups=read(layer)
        if sorted(i for v in groups.values() for i in v)!=list(range(len(rows))):raise ValueError('Layer plan must cover each part once')
        meta=read(model.with_name('units.json'))
        found={item.get('node',f'part_{i:03}'):item['layer'] for i,item in enumerate(meta)}
        if set(found)!=set(geo) or len(meta)!=len(geo):fail.append('layer metadata')
        for group,indices in groups.items():
            for i in indices:
                for n in rows[i].get('units',[]):
                    if found.get(n)!=group:fail.append(f'layer {i} {n} expected {group}')
    elif strict:fail.append('no layers.json')
    if not fail:
        union=tr.boolean.union(list(geo.values()),engine='manifold')
        result['volumes']=[float(a.volume) for a in union.split(only_watertight=False)]
        result['watertight']=bool(union.is_watertight)
        if not result['watertight'] or len(result['volumes'])!=1 or result['volumes'][0]<=0:fail.append('shells')
    if cfg.exists() and set(geo)=={n for r in rows for n in r.get('units',[])}:
        result['config']=sha(cfg)
        w=read(cfg)
        for i in set(k for r in w for k in r['parts']):
            if not 0<=i<len(rows):raise ValueError(i)
            dst=np.concatenate([np.empty((0,3,3))]+[geo[n].triangles for n in rows[i]['units']])
            np.savez(out/f'{i}.npz',src=source[ids==i],dst=dst)
        for factor in [1,2]:
            spec=cfg
            if factor!=1:
                for c in w:
                    c['step']/=factor;c['size']=[k*factor for k in c['size']]
                    if 'channel' in c:c['channel']['columns']=[[l*factor,r*factor] for l,r in c['channel']['columns']]
                spec=out/'fine.json';write(spec,w)
            name=f'x{factor}';dest=out/name
            run(out,spec,dest)
            checks=read(dest/'results.json')['checks']
            result['windows'][name]=len(checks)
            for r in checks:
                if r['flags']:fail.append(name+' '+r['name']+' '+','.join(r['flags']))
    elif not cfg.exists() and strict:fail.append('no interfaces.json')
    write(out/'result.json',result)
    print(json.dumps(result,ensure_ascii=False))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('project',type=Path);p.add_argument('model',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--budget',type=int,default=150)
    a=p.parse_args()
    if check(a.project,a.model,a.out,a.budget)['flags']:sys.exit(2)
