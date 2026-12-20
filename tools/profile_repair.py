# Besiege LowPoly | Copyright (c) 2026 xsd
"""Bounded first-hit repair on free rims. Never infer contact solely from proximity."""
from dataclasses import replace
import numpy as np
import trimesh as tr
from shared_edges import network, broken
from hybridfit.codec import checked, sample
from hybridfit.ray import engine
from flowlines import orientation, unit
from seam_profiles import trace, nearest_rim, classify, continuous, X


def frames(rows):
    a=np.concatenate([np.asarray(v['frames'],float) for v in rows])
    if a.ndim!=2 or a.shape[1]!=10 or not np.isfinite(a).all() or (a[:,9]<=0).any():
        raise ValueError('Invalid probe coordinates')
    return a[:,:3],a[:,3:6],a[:,6:9],a[:,9]


def extrude(spec,i,delta,free):
    # Keep original curvature of adjacent free edges. Common controls cannot move.
    p=np.asarray(spec.nodes,float)
    mid=np.asarray(spec.mids,float)
    change=np.zeros_like(p)
    for j in [i,(i+1)%4]:
        if j in free:change[j]=delta
    m=mid+.5*(change+np.roll(change,-1,axis=0))
    m[i]=mid[i]+delta
    return replace(spec,nodes=p+change,mids=m)


def propose(specs,geo,records,source,cuts,eligible,factor,*,amplitudes=(.7,1.15,1.7), alternatives=1):
    """Evaluate independent proposals. Require contact improvement at the old positions.
    Callers must recheck old masks, local features, light lines and newly created edges.
    """
    if alternatives<1 or not amplitudes or not np.isfinite(amplitudes).all() or min(amplitudes)<=0:
        raise ValueError('Invalid trial range')
    if set(geo)!=set(specs) or set(geo)!=set(records) or set(eligible)-set(specs):
        raise ValueError('Inconsistent panel inventory')
    if not np.array_equal(cuts['offsets'],X) or not np.isfinite(factor) or factor<=0:
        raise ValueError('Invalid scale or profile spacing')
    pins={k:set() for k in eligible}
    for group in network(specs):
        for k,i in group:
            if k in pins:pins[k].update([i,(i+1)%4,i+4])
    rows=cuts['runs']
    if not rows:return []
    base=frames(rows)
    size=source.scale
    src=engine(source)
    shifts=(0.,.45,-.45)
    ref=np.vstack([trace(src,base,1.5*size,tilt=t)[0] for t in shifts])
    original=engine(tr.util.concatenate(list(geo.values())))
    cur=np.vstack([trace(original,base,1.5*size,tilt=t)[0] for t in shifts])
    valid=continuous(ref)
    idx=np.repeat(np.arange(len(rows)),[len(v['frames'])for v in rows])
    choices={}
    for j,r in enumerate(rows):
        if not (r['priority'] or r['kind']=='miss' or (r['kind']=='third_surface' and r['samples']>=2)):continue
        for k in r['parts']:
            if k not in pins:continue
            s=specs[k]
            if len(s.nodes)!=4 or s.mask:continue
            rim=nearest_rim(geo[k],records[k]['grid'],np.array(r['point']),np.array(r['normal']))
            if not rim or rim['edge']+4 in pins[k] or rim['distance']>1.2*r['radius']:continue
            choices.setdefault((k,rim['edge']),[]).append(j)
    result=[]
    for k in sorted({k for k,i in choices}):
        box=geo[k].bounds
        border=size*.005
        in_area=np.all((base[0]>=box[0]-border-base[3][:,None])&
                       (base[0]<=box[1]+border+base[3][:,None]),1)
        use=np.tile(in_area,len(shifts))
        view=tuple(v[in_area] for v in base)
        fixed=engine(tr.util.concatenate([g for key,g in geo.items() if key!=k]))
        rest=np.vstack([trace(fixed,view,1.5*size,tilt=t)[0]for t in shifts])
        ok=valid[use]
        old=cur[use]
        A=ref[use]
        index=np.tile(idx[in_area],len(shifts))
        def quality(d):
            defect=classify(d)[0]
            depth=np.clip(np.nan_to_num(d,nan=-4),-3.,3.)
            # Do not let disappearance of a shoulder score as closure.
            well=(np.abs(depth).max(1)<.88)&continuous(d)
            resid=np.minimum(np.abs(depth-np.nan_to_num(A)),1.)
            error=resid.mean(1)+resid.max(1)*.4+.9*defect+.35*(~well)
            return error,defect,well
        loss,bad,good=quality(old)
        for (key,i),group in choices.items():
            if key!=k:continue
            goal=ok & np.isin(index,group)
            if not (goal&bad).any():continue
            spec=specs[k]
            p=np.roll(np.array(spec.nodes),-i,axis=0)
            axis=unit(p[1]-p[0])
            raw=(p[0]+p[1]-p[2]-p[3])*.5
            across=raw-axis*(raw@axis)
            direction=unit(across)
            limit=min(.09*np.linalg.norm(across),size*factor*.003)
            width=np.median([rows[j]['width_bounds'][1]for j in group])*factor
            normals=np.array([rows[j]['normal'] for j in group])
            n=unit(normals.mean(0))
            tangent=unit(direction-n*(n@direction))
            options=[]
            pins_free=set(range(4))-pins[k]
            modes=[pins_free] if alternatives==1 else [pins_free,set(),pins_free&{i},pins_free&{(i+1)%4}]
            seen=set()
            for vec,free in [(v,f) for v in (direction,tangent) for f in modes]:
                if np.linalg.norm(vec)<.9:continue
                for step in sorted({min(limit,width*t) for t in amplitudes}):
                    trial=extrude(spec,i,step*vec,free)
                    identity=np.vstack((trial.nodes,trial.mids)).round(5).tobytes()
                    if identity in seen:continue
                    seen.add(identity)
                    try:
                        surface=checked(trial)
                        mesh=sample(trial,factor)
                        if mesh.volume<0:mesh.invert()
                        if not mesh.is_volume or orientation(mesh,[surface.width,surface.height]):continue
                    except (ValueError,AssertionError):continue
                    tree=engine(mesh)
                    d=np.fmax(rest,np.vstack([trace(tree,view,1.5*size,tilt=t)[0]for t in shifts]))
                    score,defect,well=quality(d)
                    closed=int((goal & bad & well).sum())
                    removed=int((goal & bad & ~defect).sum())
                    if not removed or (ok&~bad&defect).any() or (ok&good&~well).any():continue
                    gain=(loss-score)[ok].sum()
                    if gain<=0 or (loss-score)[goal].sum()<=0:continue
                    options.append((trial,dict(part=k,edge=i,targets=group,closed=closed,
                        removed=removed,gain=float(gain),step=float(step/factor))))
            if options:
                options.sort(key=lambda x:(-x[1]['closed'],-x[1]['gain'],x[1]['step']))
                result.extend(options[:alternatives])
    return sorted(result,key=lambda x:-x[1]['gain'])


def apply(specs,proposals):
    result=dict(specs)
    changed=set()
    for trial,item in proposals:
        if item['part'] in changed:raise ValueError('Reprobe before editing another edge on this panel')
        changed.add(item['part'])
        result[item['part']]=trial
    if broken(specs,result):raise ValueError('Original common edge separated')
    return result
