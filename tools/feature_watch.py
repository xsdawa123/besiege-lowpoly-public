# Besiege LowPoly | Copyright (c) 2026 xsd
"""Mesh-only feature proposals and paired refinement. No catalogue of object types."""
import numpy as np
from parts import read,write,digest
from hashlib import sha256
import json


def discover(tri,ids):
    """Group equivalent geometric edges before splitting by functional owner."""
    v,inv=np.unique(tri.reshape(-1,3),axis=0,return_inverse=True)
    corner=inv.reshape(-1,3)
    f=np.arange(len(tri)).repeat(3)
    edge=np.stack([corner,np.roll(corner,-1,axis=1)],-1).reshape(-1,2)
    order=np.lexsort(np.sort(edge,axis=1).T)
    ordered=np.sort(edge[order],axis=1)
    starts=np.flatnonzero(np.r_[True,(ordered[1:]!=ordered[:-1]).any(1)])
    count=np.diff(np.r_[starts,len(edge)])
    left=order[starts]
    right=order[starts+(count==2)]
    a,b=f[left],f[right]
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    n/=np.linalg.norm(n,axis=1,keepdims=True).clip(1.e-24)
    tilt=np.arccos(np.clip((n[a]*n[b]).sum(1),-1,1))
    angle=np.rad2deg(tilt)
    concave=((tri[b].mean(1)-tri[a].mean(1))*n[a]).sum(1)>0
    kind=np.where(count!=2,'boundary',np.where(ids[a]!=ids[b],'interface',
         np.where(angle<30,'turn',np.where(concave,'valley','crest'))))
    valid=(count!=2)|(ids[a]!=ids[b])|(angle>8)
    pt=v[edge[left]]
    length=np.linalg.norm(pt[:,1]-pt[:,0],axis=1)
    mid=pt.mean(1)
    result=[]
    for i in np.unique(ids):
        ix=np.flatnonzero(((ids[a]==i)|(ids[b]==i))&valid&(length>0))
        size=np.linalg.norm(np.ptp(tri[ids==i].reshape(-1,3),axis=0))
        if not size:continue
        # Retain separate kinds; avoid a long perimeter crowding out a short crease.
        candidates=[]
        for tag in sorted(set(kind[ix])):
            sel=ix[kind[ix]==tag]
            score=length[sel]*(1 if tag in ('boundary','interface') else np.sqrt(tilt[sel]))
            kept=[]
            for k in sel[np.argsort(-score,kind='stable')]:
                if any(np.linalg.norm(mid[k]-mid[j])<.10*size for j in kept):continue
                kept.append(k)
                if len(kept)==3:break
            for k in kept:
                face=int(a[k] if ids[a[k]]==i else b[k])
                candidates.append(dict(id=f'{face}-{tag}-{int(k)}',face=face,kind=str(tag),
                    midpoint=mid[k].tolist(),ends=pt[k].tolist(),degrees=float(angle[k]),
                    incidence=int(count[k]),length=float(length[k])))
        result.append(dict(index=int(i),span=float(size),ranked=candidates))
    return result


def covered(x,chain,tol):
    q=np.asarray(x)
    a,b=chain[:-1],chain[1:]
    d=b-a
    t=(((q-a)*d).sum(1)/(d*d).sum(1).clip(1e-24)).clip(0,1)
    return bool((np.linalg.norm(q-(a+t[:,None]*d),axis=1)<=tol).any())


def analyze(ledger,tri,pieces,rankings):
    rows=[]
    for group in rankings:
        row=ledger[group['index']]
        traces=[]
        for feature in row['features']:
            anchors=[row['anchors'][k] for k in feature['trace']]
            traces.append((feature['name'],{pieces[i] for i,j in anchors},
                np.array([tri[i,j] for i,j in anchors]),feature['tolerance']))
        candidates=[]
        for p in group['ranked']:
            matches=[name for name,owners,q,tol in traces if pieces[p['face']] in owners
                     and covered(p['midpoint'],q,tol)]
            candidates.append(dict(p,covered=matches))
        rows.append(dict(part=row['name'],candidates=candidates,
                         unmatched=[p['id'] for p in candidates if not p['covered']]))
    return rows


def catalog(root,ledger,tri,ids,pieces):
    matches=analyze(ledger,tri,pieces,discover(tri,ids))
    write(root/'profiles/feature-watch.json',dict(source=digest(root/'input/mesh.npz'),
          plan=digest(root/'plan.json'),proposals=matches))
    print('Unmatched ranked edges:',sum(len(r['unmatched']) for r in matches),
          'Review profiles/feature-watch.json. No inferred approvals.')


def review(root,ledger,tri,ids,pieces):
    from structure import text
    path=root/'profiles/feature-watch.json'
    if not path.exists():return ['Rebuild profiles for feature-watch evidence']
    r=read(path)
    if (r['source']!=digest(root/'input/mesh.npz') or r['plan']!=digest(root/'plan.json')
        or r['proposals']!=analyze(ledger,tri,pieces,discover(tri,ids))):
        return ['Changed feature evidence, rerun profiles']
    errors=[]
    for row,det in zip(ledger,r['proposals'],strict=True):
        if not det['unmatched']:continue
        needed={p['kind'] for p in det['candidates'] if not p['covered']}
        notes=row.get('edge_review',{})
        if not needed<=notes.keys() or any(not text(notes[k]) for k in needed):
            errors.append(row['name']+' review untraced edge families: '+str(sorted(needed)))
    return errors


def refine(ref,model,origins,direction,size,tol,levels=3):
    """Stratified probes across every cell, then subdivide high-risk cells."""
    from local_review import shoot
    grid=origins[2:].reshape(size,size,3)
    base=grid[:-1,:-1].reshape(-1,3)
    u=grid[0,1]-grid[0,0]
    v=grid[1,0]-grid[0,0]
    stats=[]
    total=0
    first=None
    for level in range(levels):
        if not len(base):break
        pattern=np.array([[0,0],[1,0],[0,1],[1,1],[.5,.5],[.25,.75],[.75,.25]])
        rays=(base[:,None]+pattern[None,:,0,None]*u+pattern[None,:,1,None]*v).reshape(-1,3)
        x,ia=shoot(ref,rays,direction)
        y,ib=shoot(model,rays,direction)
        valid=np.isfinite(x)&np.isfinite(y)
        delta=np.zeros(len(x))
        delta[valid]=y[valid]-x[valid]
        leak=np.isfinite(x)&~np.isfinite(y)
        fill=np.isfinite(y)&~np.isfinite(x)
        bad=leak|fill|(abs(delta)>tol)
        # Nearest equal-depth facets on opposite sides of a silhouette are not interchangeable.
        def contrast(z,owner):
            a=np.where(np.isfinite(z),z,0).reshape(-1,len(pattern))
            return (np.ptp(owner.reshape(a.shape),axis=1)>0)|(np.ptp(a,axis=1)>tol)
        active=contrast(x,ia)|contrast(y,ib)|bad.reshape(-1,len(pattern)).any(1)
        if bad.any() and first is None:
            j=np.flatnonzero(bad)[0]
            first=dict(origin=rays[j].tolist(),reference=int(ia[j]),candidate=int(ib[j]),
                       offset=float(delta[j]) if valid[j] else None)
        stats.append(dict(level=level,cells=len(base),probes=len(x),active=int(active.sum()),
            leak=int(leak.sum()),filled=int(fill.sum()),deep=int((delta>tol).sum()),
            shallow=int((delta< -tol).sum()),peak=float(np.max(abs(delta)))))
        total+=len(x)
        if level+1==levels:break
        u=u*.5
        v=v*.5
        base=(base[active,None]+np.array([u*0,u,v,u+v])[None]).reshape(-1,3)
    return dict(levels=stats,probes=total,witness=first,failed=first is not None)
