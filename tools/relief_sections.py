# Besiege LowPoly | Copyright (c) 2026 xsd
"""Detect step and reveal errors even if the candidate has no edge to probe."""
import numpy as np
import trimesh as tr
from hybridfit.ray import engine,cast
from shading import unit


def sample(tree,window,span):
    eye,scan,center=[np.asarray(window[k],float) for k in ('eye','scan','center')]
    width,height=[float(window[k]) for k in ('width','height')]
    cols,count=window.get('columns',41),window.get('samples',257)
    if (any(a.shape!=(3,) or not np.isfinite(a).all() for a in (eye,scan,center))
            or np.linalg.norm(np.cross(unit(eye),unit(scan)))<1e-6
            or not np.isfinite([width,height]).all() or min(width,height)<=0
            or type(cols)!=int or type(count)!=int or cols<3 or count<33):
        raise ValueError('Invalid relief window')
    z=unit(eye)
    along=unit(np.cross(z,scan))
    across=np.cross(along,z)
    origin=center+z*span+np.linspace(-height/2,height/2,cols)[:,None,None]*along
    p=(origin+np.linspace(-width/2,width/2,count)[None,:,None]*across).reshape(-1,3)
    hits=cast(tree,p,np.broadcast_to(-z,p.shape).copy())
    return ((hits-center)@z).reshape(cols,count)


def events(d,step):
    # One signed event for each contiguous steep run, plus actual opening boundaries.
    v=np.diff(d)
    valid=np.isfinite(d)
    edges=[(int(j),2 if valid[j+1] else -2) for j in np.flatnonzero(np.diff(valid))]
    for sign in (1,-1):
        active=sign*v>step
        borders=np.flatnonzero(np.diff(np.r_[False,active,False]))
        for a,b in borders.reshape(-1,2):
            if abs(d[b]-d[a])>=2*step:
                edges.append((int(a+np.argmax(abs(v[a:b]))),sign))
    return sorted(edges)


def match(src,dst,tolerance):
    # Monotone alignment. A single candidate step cannot cover several terraces.
    row=[(0,0)]*(len(dst)+1)
    for i,a in src:
        prev=row
        row=[(0,0)]
        for k,(j,b) in enumerate(dst):
            best=max(prev[k+1],row[k])
            if a==b and abs(i-j)<=tolerance:
                best=max(best,(prev[k][0]+1,prev[k][1]-abs(i-j)))
            row.append(best)
    count,neg=row[-1]
    return len(src)-count,len(dst)-count,-neg


def score(a,b,step):
    if a.shape!=b.shape or not np.isfinite(a).any() or not np.isfinite(step) or step<=0:
        raise ValueError('No source coverage or invalid grid')
    rows=[]
    for i,(u,v) in enumerate(zip(a,b)):
        x,y=events(u,step),events(v,step)
        lost,extra,error=match(x,y,max(2,round(len(u)*.02)))
        rows.append(dict(index=i,source=x,observed=y,missing=lost,extra=extra,shift=error*step))
    ref,hit=np.isfinite(a),np.isfinite(b)
    err=np.abs(a[ref&hit]-b[ref&hit])
    return dict(missing_hits=int((ref&~hit).sum()),filled=int((~ref&hit).sum()),
                mean=float(err.mean()) if err.size else None,
                p95=float(np.percentile(err,95)) if err.size else None,
                missing=sum(r['missing'] for r in rows),extra=sum(r['extra'] for r in rows),
                matched=sum(len(r['source'])-r['missing'] for r in rows),rows=rows)


def inspect(source,models,windows):
    trees=[engine(m) for m in [source,*models]]
    report={}
    for item in windows:
        name,win=item['name'],item['window']
        if name in report:raise ValueError('Duplicate relief window')
        span=2*source.scale+np.linalg.norm(source.centroid-np.asarray(win['center']))
        a,*values=[sample(tree,win,span) for tree in trees]
        rows=[score(a,b,win['width']/(a.shape[1]-1)) for b in values]
        regressed=[]
        if len(rows)==2:
            for key in ('missing_hits','filled','mean','p95','missing','extra'):
                if None in [rows[0][key],rows[1][key]] or rows[1][key]>rows[0][key]:
                    regressed.append(key)
        report[name]=dict(window=win,results=rows,regressed=regressed)
    return report

def review(source,model,windows,prior=None):
    models=[model] if prior is None else [tr.util.concatenate(list(prior.values())),model]
    data=inspect(source,models,windows)
    issues={}
    for item in windows:
        name=item['name']
        row=data[name]['results'][-1]
        problems=list(data[name]['regressed'])
        if row['mean'] is None:problems.append('no matched rays')
        limits=item.get('limits',{})
        for key in ('missing_hits','filled','missing','extra','mean','p95'):
            bound=limits.get(key,0)
            if not np.isfinite(bound) or bound<0:raise ValueError('Invalid feature limit')
            if row[key] is None or row[key]>bound:problems.append('limit '+key)
        if problems:issues[name]=problems
    return data,issues
