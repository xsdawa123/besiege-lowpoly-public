# Besiege LowPoly | Copyright (c) 2026 xsd
"""Try a confirmed, full-length, smooth joint on two ID73 sheets. Never edit the input."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import trimesh as tr
from hybridfit.codec import checked, sample, load, Spec, dump
from hybridfit.ray import engine
from rail_fit import align, deform, length, matches, rim_frame, unit
from flowlines import orientation
from seam_profiles import trace
from shading import boundary_samples, hits


def dense_check(tree, frames, distance, tilt):
    # Uniform spacing catches a narrow opening that moves away from the old center.
    p,n,u,r = frames
    t=(np.arange(256)+.5)/128-1
    q=p[:,None]+(r[:,None]*u)[:,None]*t[None,:,None]
    along=unit(n+tilt*np.cross(n,u))
    rays=np.repeat(along,len(t),axis=0)
    a=q.reshape(-1,3)
    xyz,i,_=tree.intersects_location(a+distance*rays,-rays,multiple_hits=False)
    z=np.full(len(a),np.nan)
    z[i]=((xyz-a[i])*np.repeat(n,len(t),axis=0)[i]).sum(1)
    return z.reshape(len(p),-1)/r[:,None]


def propose(source, specs, pair, factor, eye, limit, fixed=()):
    """Source coordinates for distances. The caller identifies the same rigid surface."""
    k,e,l,f = pair
    if (k==l or e not in range(4) or f not in range(4) or
            not np.isfinite([factor,limit]).all() or min(factor,limit)<=0 or
            np.shape(eye)!=(3,) or not np.isfinite(eye).all() or length(np.array(eye))<=0 or
            set(fixed)-{k,l}):
        raise ValueError('Invalid join, scale, view or fixed parts')
    panels = {n:checked(specs[n]) for n in (k,l)}
    options = [p for p in matches(panels,set(panels),limit*factor*2) if p[:4]==tuple(pair)]
    if len(options)!=1:
        return None, dict(reason='not_matching_full_edges')
    order = options[0][4]
    t = np.linspace(.05,.95,21)
    a,u,r = rim_frame(panels[k],e,t)
    b,v,s = rim_frame(panels[l],f,t[::order])
    across = unit(u-v)
    normal = unit(np.cross(np.gradient(a+b,axis=0),across))
    sign = 1 if (normal@unit(np.asarray(eye))).mean()>0 else -1
    normal *= sign
    if np.min(normal@unit(np.asarray(eye)))<.35 or np.max((u*v).sum(1))>-.5:
        return None, dict(reason='ambiguous_or_stacked')
    across = unit(across-normal*(normal*across).sum(1)[:,None])
    top = a+r*np.sign((r*normal).sum(1))[:,None]
    other = b+s*np.sign((s*normal).sum(1))[:,None]
    centers = (top+other)/2/factor
    radius = np.maximum(3*limit,3*np.maximum(length(r),length(s))/factor)
    frames = centers,normal,across,radius
    dist = source.scale*2
    ref_tree = engine(source)
    tilts = (0.,-.42,.42)
    refs = [trace(ref_tree,frames,dist,tilt=w)[0] for w in tilts]
    from seam_profiles import continuous
    # Refuse to bridge a real slot, lip, edge, uncertain back surface or unmeasured rim.
    if any(not continuous(ref).all() or np.max(abs(ref))>.55 for ref in refs):
        return None,dict(reason='source_not_continuous_or_hidden')
    uniform = [dense_check(ref_tree,frames,dist,w) for w in tilts]
    if any(not np.isfinite(z).all() or np.max(abs(np.diff(z)))>.018 or
           np.max(abs(np.diff(z,n=2)))>.0012 for z in uniform):
        return None,dict(reason='source_not_continuous_at_fine_pitch')
    def evaluate(candidate):
        gx, rec = {}, {}
        for key, spec in candidate.items():
            panel = checked(spec)
            mesh = sample(spec,factor)
            grid = [panel.width,panel.height]
            if not mesh.is_volume or orientation(mesh,grid):
                raise ValueError('invalid candidate')
            gx[key],rec[key] = mesh,dict(grid=grid)
        obj = tr.util.concatenate(list(gx.values()))
        normals,owner = boundary_samples(gx,rec)
        tree=engine(obj)
        tests=[]
        for w,ref in zip(tilts,refs):
            z,who = trace(tree,frames,dist,owner,w)
            if not ((who[:,0]==0)&(who[:,-1]==1)).all():
                raise ValueError('unverified shoulder')
            dense=dense_check(tree,frames,dist,w)
            ref=np.column_stack([ref,uniform[len(tests)]])
            z=np.column_stack([z,dense])
            miss=~np.isfinite(z)
            err=np.where(miss,1.,abs(z-ref))
            jump=float(abs(np.diff(dense)).max()) if np.isfinite(dense).all() else None
            tests.append(dict(misses=int(miss.sum()),peak=float(err.max()),mean=float(err.mean()),step=jump))
        offset=across*radius[:,None]*.24
        origins=(centers+dist*normal)[:,None]+np.stack([-offset,offset],axis=1)
        rays=-np.repeat(normal,2,axis=0)
        n,labels=hits(tree,obj,normals,owner,origins.reshape(-1,3),rays)
        if not np.array_equal(labels,np.tile([0,1],len(t))):
            raise ValueError('ambiguous normal pair')
        n[(n*rays).sum(1)>0]*=-1
        turn=np.degrees(np.arccos(np.clip((n[::2]*n[1::2]).sum(1),-1,1)))
        if not np.isfinite(turn).all():
            raise ValueError('invalid normals')
        return dict(views=tests, peak_deg=float(turn.max()))
    original={name:specs[name] for name in (k,l)}
    try:
        base=evaluate(original)
    except ValueError as exc:
        return None,dict(reason=str(exc))
    report=dict(before=base, attempts=[], reason='no_safe_improvement')
    winner=None
    best=sum(x['mean'] for x in base['views'])
    planar = all(p.straight for p in panels.values()) and np.min(normal@normal[10])>.9999
    # On a flat patch, lifting only the shared rail can replace a gap by a crease.
    # Also try preserving the entire tangent plane. Adjacent joins need a full audit.
    variants = [(h,False) for h in (.08,.18,.32)]
    if planar:
        variants.extend([(h,True) for h in (.08,.18,.32)])
    for overlap, preserve_plane in variants:
        moves=align(panels,options,[sign],limit*factor,fraction=overlap,fixed=fixed)
        if not moves:
            continue
        for strength in (1.,.75,.5):
            log=dict(overlap=overlap,strength=strength,preserve_plane=preserve_plane)
            report['attempts'].append(log)
            try:
                change={key:deform(original[key],delta,strength) for key,delta in moves.items()}
                if preserve_plane:
                    n=normal[10]
                    for key,spec in list(change.items()):
                        edge=e if key==k else f
                        delta=(np.asarray(spec.nodes)-original[key].nodes)@n
                        lift=delta[[edge,(edge+1)%4]].mean()
                        extra=(lift-delta)[:,None]*n
                        q=np.asarray(spec.nodes)+extra
                        mid=np.asarray(spec.mids)+.5*(extra+np.roll(extra,-1,axis=0))
                        if max(length(q-original[key].nodes).max(),length(mid-original[key].mids).max())>limit*factor:
                            raise ValueError('move limit')
                        change[key]=replace(spec,nodes=q,mids=mid)
                trial=evaluate({**original,**change})
            except (ValueError,np.linalg.LinAlgError) as exc:
                log['reject']=str(exc)
                continue
            log.update(trial)
            if trial['peak_deg']>min(9.,base['peak_deg']+.01):
                log['reject']='normal_jump'
                continue
            if any(x['misses'] or x['step']>.018 or x['peak']>min(.15,y['peak']+1.e-6) or x['mean']>y['mean']+1.e-6
                   for x,y in zip(trial['views'],base['views'])):
                log['reject']='profile_or_gap'
                continue
            cost=sum(x['mean'] for x in trial['views'])
            if cost+1.e-6 < best:
                best,winner=cost,change
                report.update(reason='local_trial_only',selected=len(report['attempts'])-1)
    return winner,report


if __name__=='__main__':
    import argparse
    from parts import digest
    from optics import raw_mesh
    from visual import emit
    from residual import readback
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('draft',type=Path)
    cli.add_argument('output',type=Path)
    cli.add_argument('--pair',nargs=4,required=True,metavar=('A','EDGE_A','B','EDGE_B'))
    cli.add_argument('--eye',nargs=3,type=float,required=True)
    cli.add_argument('--limit',type=float,required=True)
    cli.add_argument('--fixed',action='append',default=[])
    args=cli.parse_args()
    if args.output.exists():
        cli.error('Choose a new output folder')
    data=load(args.draft/'skins.json')
    meta=load(args.draft/'author.json')
    if meta['obj']!=load(args.root/'input/input.json')['hash'] or digest(args.draft/'all.glb')!=data['glb_sha256']:
        cli.error('Stale draft or source')
    readback(args.draft)
    records=data['records']
    specs={k:Spec(**v['spec']) for k,v in records.items()}
    a,b,c,d=args.pair
    changes,log=propose(raw_mesh(args.root),specs,(a,int(b),c,int(d)),data['game_units_per_source'],
                        args.eye,args.limit,args.fixed)
    log.update(parent=data['glb_sha256'],pair=args.pair,eye=args.eye,limit=args.limit,fixed=args.fixed)
    if changes:
        if any(records[k]['kind'] not in ('curve','coons') for k in changes):
            cli.error('Only free quadrilateral sheets may move')
        units={k:(changes.get(k,spec),records[k]['kind']) for k,spec in specs.items()}
        emit(args.output,units,data['game_units_per_source'],data.get('layers'))
        dump(args.output/'author.json',dict(obj=meta['obj'],trial_parent=data['glb_sha256']))
    else:
        args.output.mkdir(parents=True)
    dump(args.output/'trial.json',log)
    print(log['reason'])
    if not changes:
        raise SystemExit(2)
