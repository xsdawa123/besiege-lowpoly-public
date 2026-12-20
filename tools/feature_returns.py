# Besiege LowPoly | Copyright (c) 2026 xsd
"""Compare sustained depth reversals, including broad ramps below the step detector."""
import numpy as np
from scipy.signal import find_peaks
from relief_sections import match


def turns(row,pitch):
    if not np.isfinite(pitch) or pitch<=0:raise ValueError('Invalid spacing')
    row=np.asarray(row,float)
    if row.ndim!=1:raise ValueError('Expected a profile')
    indices=np.flatnonzero(np.diff(np.r_[False,np.isfinite(row),False]))
    out=[]
    # A gap splits the scan. Never infer a valley at a missing ray.
    for start,end in indices.reshape(-1,2):
        for sign in (1,-1):
            ids,props=find_peaks(sign*row[start:end],prominence=3*pitch,width=2)
            out.extend((int(start+i),sign,float(depth)) for i,depth in zip(ids,props['prominences']))
    return sorted(out)


def survey(src,dst,pitch):
    if src.shape!=dst.shape or src.ndim!=2 or not np.isfinite(src).any():
        raise ValueError('Invalid source or inconsistent grids')
    rows=[]
    for i,(u,v) in enumerate(zip(src,dst)):
        a,b=turns(u,pitch),turns(v,pitch)
        lost,extra,offset=match([r[:2] for r in a],[r[:2] for r in b],max(2,round(.02*len(u))))
        rows.append(dict(index=i,reference=a,observed=b,missing=lost,extra=extra,offset=offset*pitch))
    return dict(source=sum(len(r['reference']) for r in rows),
                missing=sum(r['missing'] for r in rows),extra=sum(r['extra'] for r in rows),
                missed_samples=int((np.isfinite(src)&~np.isfinite(dst)).sum()),rows=rows)


def review(source,models,windows):
    from hybridfit.ray import engine
    from relief_sections import sample
    trees=[engine(m) for m in [source,*models]]
    results={}
    issues={}
    for entry in windows:
        key=entry['name']
        if key in results:raise ValueError('Duplicate feature window')
        win=entry['window']
        span=2*source.scale+np.linalg.norm(source.centroid-np.asarray(win['center']))
        a,*others=[sample(tree,win,span) for tree in trees]
        values=[survey(a,b,win['width']/(a.shape[1]-1))for b in others]
        results[key]=dict(window=win,results=values)
        last=values[-1]
        flags=[k for k in ('missing','extra','missed_samples') if last[k]]
        if len(values)==2:
            flags.extend('regression '+k for k in ('missing','extra','missed_samples') if last[k]>values[0][k])
        if flags:issues[key]=flags
    return results,issues
