# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from pathlib import Path
import re, json,hashlib
import numpy as np
def track(name):
    if re.search(r'nontrack_band|spare[_ -]?track|track[_ -]?spare|备用履带',str(name),re.I):return False
    return bool(re.search(r'track|tread|履带|履帶',str(name),re.I))
def segments(out,width):
    q=np.asarray(out,float)
    d=np.roll(q,-1,axis=0)-q
    if width<=0 or np.any(np.linalg.norm(d,axis=1)==0):raise ValueError('track dimensions')
    n=np.c_[-d[:,1],d[:,0]]/np.linalg.norm(d,axis=1)[:,None]
    if np.sum(q[:,0]*d[:,1])<0:n=-n
    r=np.array([p+np.linalg.solve([n[i-1],n[i]],[width,width]) for i,p in enumerate(q)])
    if np.any(((np.roll(r,-1,axis=0)-r)*d).sum(1)<=0):raise ValueError('track offset crosses corner')
    return [[q[i-1],q[i],r[i],r[i-1]] for i in range(len(q))]
def protected(root,rows,ids):
    data=Path(root)/'input'
    src=json.loads((data/'input.json').read_text(encoding='utf-8-sig'))['groups']
    offset=np.load(data/'mesh.npz')['offsets']
    hits=set()
    for i,name in enumerate(src):
        if track(name) and not re.search('spare|reserve|extra|decor',name,re.I):
            hits.update(np.unique(ids[offset[i]:offset[i+1]]).tolist())
    return {i for i,r in enumerate(rows) if i in hits or r.get('role')=='track' or track(r['name'].split()[0])}
def fingerprint(meshes):
    hashes=[]
    for m in meshes:
        p=np.unique(m.vertices.astype('f'),axis=0)
        if len(p)!=8:raise ValueError('track needs 8 corners per prism')
        hashes.append(hashlib.sha256(p.tobytes()).hexdigest())
    return sorted(hashes)
def verify(root,rows,ids,geo,model):
    folder=model.parent
    saved=folder/'skins.json'
    rec=json.loads(saved.read_text(encoding='utf-8-sig'))['records'] if saved.exists() else {}
    info=folder/'units.json'
    labels={a.get('node','part_%03d'%i):a for i,a in enumerate(json.loads(info.read_text(encoding='utf-8-sig')))} if info.exists() else {}
    result={}
    hits=protected(root,rows,ids)
    for i,r in enumerate(rows):
        if any(track(labels.get(k,{}).get('zone','')) for k in r.get('units',[])):hits.add(i)
    for i in hits:
        keys=rows[i]['units']
        if not keys:raise ValueError('missing track')
        for k in keys:
            if labels[k]['kind']!='prism4' or (saved.exists() and (rec[k]['curved_edges'] or len(rec[k]['from_units'])!=1)):raise ValueError('track must be straight and unmerged '+k)
        if len(set(keys))!=len(keys) or len(keys)<3:raise ValueError('incomplete track')
        result[str(i)]=fingerprint([geo[k] for k in keys])
        # Every mitred joint shares a full four-corner section.
        loops=[set(map(tuple,np.rint(geo[k].vertices*1e5).astype(int))) for k in keys]
        neighbours=[{j for j,v in enumerate(loops) if len(v & u)==4} for u in loops]
        if any(len(x)!=2 for x in neighbours):raise ValueError('open or branching track '+str(i))
        seen={0}
        while True:
            more=seen.union(*(neighbours[j] for j in seen))
            if seen==more:break
            seen=more
        if len(seen)!=len(keys):raise ValueError('separate left and right track rows')
    lock=Path(root)/'track-baseline.json'
    if lock.exists() and result!=json.loads(lock.read_text(encoding='utf-8-sig')):raise ValueError('track count or vertices changed')
    return result
