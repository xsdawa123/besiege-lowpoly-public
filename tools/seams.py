# Besiege LowPoly | xsd
"""Discover exterior patch seams, propose shared controls and validate actual ID73 meshes."""
import argparse,copy,itertools,hashlib,shutil
from collections import defaultdict
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import trimesh as tr
from hybridfit.codec import Spec,checked,sample,entry,load,dump,write_records
from hybridfit.ray import engine
from hybridfit.tracks import protected,track
from parts import partition,digest
from residual import readback

norm=np.linalg.norm
def unit(x):
    return x/np.maximum(norm(x,axis=-1,keepdims=True),1.e-12)

def rays(tree,origins,directions):
    origins=np.ascontiguousarray(origins,dtype=float)
    directions=np.broadcast_to(directions,origins.shape).copy()
    points,ids,_=tree.intersects_location(origins,directions,multiple_hits=False)
    out=np.full(len(origins),np.nan)
    out[ids]=np.einsum('ij,ij->i',points-origins[ids],directions[ids])
    return out

def boundary(grid,j):
    return [grid[0],grid[:,-1],grid[-1,::-1],grid[::-1,0]][j]

def interpolate(line,t):
    lengths=np.r_[0,np.cumsum(norm(np.diff(line,axis=0),axis=1))]
    return np.stack([np.interp(np.asarray(t)*lengths[-1],lengths,row) for row in line.T],axis=-1)

@dataclass
class Face:
    key:str
    sp:Spec
    grid:np.ndarray
    offset:np.ndarray
    visibility:float

def outer(key,sp,factor,tree,span):
    surface=checked(sp)
    p,n=surface.grid()
    mid=surface.machine(p)/factor
    v=(surface.machine(p+n*surface.h)/factor-mid).astype(float)
    d=np.median(v.reshape(-1,3),axis=0)
    if norm(d)<1.e-8 or np.quantile(norm(v-d,axis=-1),.85)>.04*norm(d):return None
    faces=[]
    for sign in [1,-1]:
        grid=mid+sign*d
        probe=(grid[:-1,:-1]+grid[1:,1:])*.5
        # actual triangle centroids instead of the diagonal on warped quads
        probe=(2*probe+grid[1:,:-1])/3
        outward=unit(sign*d)
        x=probe.reshape(-1,3)
        delta=rays(tree,x+span*outward,-outward)-span
        vis=float(np.mean(abs(delta)<span*.0003))
        faces.append(Face(key,sp,grid,sign*d,vis))
    face=max(faces,key=lambda f:f.visibility)
    return face if face.visibility>.04 else None

@dataclass
class Pair:
    a:str
    i:int
    b:str
    j:int
    flip:bool
    length:float
    cost:float

def edge(frame,pair):
    a=boundary(frame[pair.a].grid,pair.i)
    b=boundary(frame[pair.b].grid,pair.j)
    return a,b[::-1] if pair.flip else b

def match(frame):
    lines={(key,i):boundary(f.grid,i) for key,f in frame.items() for i in range(4)}
    choices=[]
    for ((a,i),x),((b,j),y) in itertools.combinations(lines.items(),2):
        if a==b or unit(frame[a].offset)@unit(frame[b].offset)<-.3:continue
        u=x[-1]-x[0];v=y[-1]-y[0];L=min(norm(u),norm(v))
        if L<1.e-7 or abs(unit(u)@unit(v))<.88:continue
        reverse=bool(u@v<0)
        if reverse:y=y[::-1]
        if norm(x[[0,-1]]-y[[0,-1]],axis=1).max()>.32*L:continue
        t=np.linspace(0,1,21)
        err=norm(interpolate(x,t)-interpolate(y,t),axis=1)
        if np.mean(err)>.16*L:continue
        choices.append(Pair(a,i,b,j,reverse,float(L),float(err.mean()/L)))
    taken=set();result=[]
    for p in sorted(choices,key=lambda p:p.cost):
        ends={(p.a,p.i),(p.b,p.j)}
        if ends & taken:continue
        taken.update(ends);result.append(p)
    return result

def inspect_data(project,folder):
    records=load(folder/'skins.json')
    factor=records['game_units_per_source']
    if not np.isfinite(factor) or factor<=0:raise ValueError('Invalid scale')
    manifest=load(project/'inventory/inventory.json')
    if manifest['source']!=digest(project/'input/mesh.npz') or manifest['mapping']!=digest(project/'inventory/faces.npz'):
        raise ValueError('Source or inventory changed')
    if (folder/'plan.json').exists() and load(folder/'plan.json')!=load(project/'plan.json'):
        raise ValueError('Stale project mapping')
    if records['glb_sha256']!=digest(folder/'all.glb'):raise ValueError('Model mismatch')
    meshes,names=readback(folder)
    actual=dict(zip(names,meshes,strict=True))
    rows,ids=partition(project/'inventory',project/'plan.json')
    if set(actual)!={n for row in rows for n in row['units']}:raise ValueError('Mapping mismatch')
    labels={r.get('node','part_%03d'%i):r for i,r in enumerate(load(folder/'units.json'))}
    locked=protected(project,rows,ids)
    raw=np.load(project/'input/mesh.npz')
    tri=raw['v'][raw['f']]
    groups=[]
    for idx,row in enumerate(rows):
        keys=row['units']
        if idx in locked or any(track(labels[k].get('zone','')) for k in keys):continue
        candidates={k:Spec(**records['records'][k]['spec']) for k in keys if records['records'][k]['kind']=='coons'}
        if len(candidates)<2:continue
        group=tr.util.concatenate([actual[k] for k in keys]);span=group.scale*1.3
        mesh=engine(group)
        faces={k:f for k,s in candidates.items() if (f:=outer(k,s,factor,mesh,span)) is not None}
        pairs=match(faces)
        if not pairs:continue
        src=tri[ids==idx].reshape(-1,3)
        ref=engine(tr.Trimesh(src,np.arange(len(src)).reshape(-1,3),process=False))
        groups.append((row,faces,pairs,span,ref,mesh))
    return records,actual,groups


def strip(pair,faces,span,ref,count=37,across=97,angle=0):
    a,b=edge(faces,pair)
    t=np.linspace(.045,.955,count)
    line=(interpolate(a,t)+interpolate(b,t))/2
    axis=unit(np.gradient(line,axis=0))
    n=unit(faces[pair.a].offset)+unit(faces[pair.b].offset)
    lateral=unit(np.cross(axis,n))
    eye=unit(np.cross(lateral,axis))
    width=min(pair.length*.16,max(.055,pair.cost*1.4)*pair.length)
    u=np.linspace(-width,width,across)
    theta=np.deg2rad(angle)
    eye,lateral=np.cos(theta)*eye+np.sin(theta)*lateral,np.cos(theta)*lateral-np.sin(theta)*eye
    pts=line[:,None,:]+lateral[:,None,:]*u[None,:,None]
    dirs=np.broadcast_to(-eye[:,None,:],pts.shape).reshape(-1,3).copy()
    org=pts.reshape(-1,3)-span*dirs
    def run(tree):
        return ((span-rays(tree,org,dirs))/pair.length).reshape(count,across)
    target=run(ref)
    finite=np.isfinite(target)
    close=np.max(abs(np.nan_to_num(target,nan=1.)),axis=1)<.28
    # Reject slots, deep steps and background instead of snapping across them.
    changes=abs(np.diff(target,axis=1))
    slots=close & (changes.max(axis=1)>.055)
    good=close & ~slots
    risk=bool(np.any(~finite[:,across*3//8:across*5//8]) or np.mean(slots)>.09 or good.mean()<.82)
    def measure(tree):
        a=run(tree)
        change=np.maximum(abs(np.diff(a,axis=1))-changes-.002,0)
        jump=np.nan_to_num(change,nan=.3).max(axis=1)
        err=abs(np.nan_to_num(a-target,nan=.3))
        return dict(jump=float(np.mean(jump[good])) if good.any() else None,
                    p90=float(np.quantile(jump[good],.9)) if good.any() else None,
                    fit=float(np.mean(err[good])) if good.any() else None,
                    lost=int((finite & ~np.isfinite(a)).sum()),
                    blocked=int((~finite & np.isfinite(a)).sum()))
    return risk,measure,line[[0,count//2,-1]]

def score_pairs(faces,pairs,span,ref,mesh):
    info=[]
    for pair in pairs:
        risk,measure,points=strip(pair,faces,span,ref)
        a,b=edge(faces,pair)
        dist=norm(interpolate(a,np.linspace(0,1,33))-interpolate(b,np.linspace(0,1,33)),axis=1)
        prior=measure(mesh)
        info.append(dict(pair=vars(pair),protected=risk,baseline=prior,stations=points,
                         separation=float(dist.max()),grid=[len(a)-1,len(b)-1]))
    return info



def regenerate(faces,pairs,factor,blend=1.,lean=0.,sag=1.,ref=None,pull=0.,retain=0.,follow=1.):
    # Each endpoint is solved once even when three plates share a corner.
    sets={}
    def join(x,y):
        group=sets.get(x,{x})|sets.get(y,{y})
        for z in group:sets[z]=group
    keys=sorted({k for p in pairs for k in (p.a,p.b)})
    for p in pairs:
        for t in [0,1]:join((p.a,(p.i+t)%4),(p.b,(p.j+(t^p.flip))%4))
    original={k:np.array(faces[k].sp.nodes)/factor+faces[k].offset for k in keys}
    nodes={k:q.copy() for k,q in original.items()}
    def project(points,directions,limits):
        pts=np.asarray(points)
        if ref is None or not pull:return pts
        eye=unit(np.array(directions))
        radius=np.array(limits)
        hit=radius-rays(ref,pts+eye*radius[:,None],-eye)
        adjust=np.where(abs(hit)<radius*.8,hit,0)
        return pts+eye*(adjust*pull)[:,None]
    def resolve(values,normals):
        center=np.mean(values,axis=0)
        N=np.array(normals)
        correction=np.sum((np.array(values)-center)*N,axis=1)
        return center+retain*np.linalg.lstsq(N,correction,rcond=.2)[0]
    groups=sorted(set(tuple(sorted(members)) for members in sets.values()))
    xs=[];ns=[];rs=[]
    for group in groups:
        xs.append(resolve([original[n][j] for n,j in group],[unit(faces[n].offset) for n,j in group]))
        ns.append(np.mean([unit(faces[n].offset) for n,j in group],axis=0))
        rs.append(.09*min(q.length for q in pairs if any(k in (q.a,q.b) for k,i in group)))
    for group,value in zip(groups,project(xs,ns,rs)):
        for k,i in group:nodes[k][i]+=blend*(value-original[k][i])
    mids={}
    for k in keys:
        d=nodes[k]-original[k]
        anchor=np.array(faces[k].sp.mids)/factor+faces[k].offset
        # Straight edges must keep their midpoint when the adjoining corner moves.
        sag0=norm(anchor-(original[k]+np.roll(original[k],-1,axis=0))/2,axis=1)
        w=np.where(sag0*factor>.01,follow,1.)
        mids[k]=anchor+w[:,None]*(d+np.roll(d,-1,axis=0))/2
    xs=[];ns=[];rs=[]
    for p in pairs:
        a,b=edge(faces,p)
        chord=lambda x:(x[0]+x[-1])*.5
        z=resolve([interpolate(e,[.5])[0]-chord(e) for e in [a,b]],[unit(faces[n].offset) for n in [p.a,p.b]])
        outward=unit(unit(faces[p.a].offset)+unit(faces[p.b].offset))
        z=z*(sag if z@outward>0 else 1.)
        q=nodes[p.a]
        xs.append((q[p.i]+q[(p.i+1)%4])*.5+z)
        ns.append(unit(faces[p.a].offset)+unit(faces[p.b].offset))
        rs.append(.075*p.length)
    for p,goal in zip(pairs,project(xs,ns,rs)):
        for k,i in [(p.a,p.i),(p.b,p.j)]:
            mids[k][i]+=blend*(goal-mids[k][i])
    result={}
    for k in keys:
        f=faces[k];sp=copy.deepcopy(f.sp)
        offset=f.offset.copy()
        if lean:
            from scipy.spatial.transform import Rotation
            rot=Rotation.from_quat(sp.rot).as_matrix()
            away=unit(offset)
            normals=[unit(faces[p.b if p.a==k else p.a].offset) for p in pairs if k in (p.a,p.b)]
            neighbors=[d for d in normals if abs(d@away)<.8]
            if neighbors:
                correction=np.mean(neighbors,axis=0)
                tilted=away+lean*(correction-away*(correction@away))
                offset=tilted*norm(offset)
                cross=np.cross(away,unit(offset))
                rot=Rotation.from_rotvec(unit(cross)*np.arcsin(min(1,norm(cross)))).as_matrix()@rot
                sp.rot=Rotation.from_matrix(rot).as_quat()
                sp.scale=np.array(sp.scale)*norm(tilted)
        sp.nodes=(nodes[k]-offset)*factor
        sp.mids=(mids[k]-offset)*factor
        sp.pos=sp.nodes.mean(0)
        result[k]=sp
    return result

def model_mesh(specs,actual,factor,keys):
    meshes={}
    for k in keys:
        if k in specs:
            sp=specs[k]
            checked(sp)
            m=sample(sp,factor)
            if m.volume<0:m.invert()
            if not m.is_volume:raise ValueError('Open or invalid '+k)
            meshes[k]=m
        else:meshes[k]=actual[k]
    return tr.util.concatenate(list(meshes.values()))



def defects(sp):
    s=checked(sp)
    p,n=s.grid()
    v=s.machine(p+n*s.h)-s.machine(p)
    return int(np.count_nonzero((v@np.median(v.reshape(-1,3),axis=0))<=0))

def profile_guards(project,row,actual):
    """Build tests from the project's own sections and dual-density windows."""
    import interfaces as I
    import setback
    rows,ids=partition(project/'inventory',project/'plan.json')
    idx=rows.index(row)
    data=np.load(project/'input/mesh.npz')
    tris=data['v'][data['f']]
    sections=[];windows=[]
    def nearby(c):
        pieces=[actual[k].triangles for j in c['parts'] if j!=idx for k in rows[j]['units']]
        return np.concatenate(pieces) if pieces else np.empty((0,3,3))
    if (project/'setbacks.json').exists():
        for c in load(project/'setbacks.json'):
            if idx not in c['parts']:continue
            mask=np.isin(ids,c['parts'])
            if 'groups' in c:
                group=np.repeat(np.arange(len(data['offsets'])-1),np.diff(data['offsets']))
                mask&=np.isin(group,c['groups'])
            sections.append((c,setback.sample(tris[mask],c),nearby(c)))
    if (project/'interfaces.json').exists():
        for w in load(project/'interfaces.json'):
            if idx not in w['parts']:continue
            for scale in (1,2):
                c=copy.deepcopy(w)
                c['step']/=scale
                c['size']=[i*scale for i in c['size']]
                if 'channel' in c:
                    c['channel']['columns']=[[a*scale,b*scale] for a,b in c['channel']['columns']]
                a=I.project(tris[np.isin(ids,c['parts'])],c)
                rest=I.project(nearby(c),c)
                windows.append((c,a,rest))
    def validate(group):
        t=group.triangles
        failures=[]
        for c,x,rest in sections:
            y=setback.sample(np.concatenate([t,rest]),c)
            v,w=[setback.setback(z,c['shoulders']) for z in (x,y)]
            if not ((v*w>0 or abs(v)<1.e-8) and abs(x-y).max()<=c['max_error'] and abs(v-w)<=c['max_delta']):
                failures.append('section '+c['name'])
        for c,a,rest in windows:
            b=np.maximum(I.project(t,c),rest)
            report=I.compare(a,b,c)[0]
            failures.extend(f"{c['name']}@{c['step']:.8g} {f}" for f in report['flags'])
        return failures
    return validate


def topology(actual,changed):
    # Closed volume alone can leave independent islands or enclosed voids.
    whole=tr.boolean.union(list(actual.values()),engine='manifold')
    if not whole.is_volume or whole.body_count!=1:
        raise ValueError('disconnected solid or internal cavity')
    return float(whole.volume)

def aggregate(info,values):
    valid=[(x['pair']['length'],v) for x,v in zip(info,values) if not x['protected']]
    def metric(key):
        return float(sum(length*v[key] for length,v in valid)/sum(length for length,v in valid))
    return {k:metric(k) for k in ('jump','p90','fit')}

def rim_trials(faces,pairs,records,actual,factor,ref):
    """Only move an existing midpoint where both original and adjacent caps are present."""
    steps={}
    for pair in pairs:
        a,b=faces[pair.a],faces[pair.b]
        if unit(a.offset)@unit(b.offset)<.95:continue
        for key,i,target in [(a.key,pair.i,b.key),(b.key,pair.j,a.key)]:
            if key not in records or target in records:continue
            f=faces[key];s=f.sp
            points=np.vstack([s.nodes[i],s.nodes[(i+1)%4],s.mids[i]])/factor+f.offset
            d=unit(f.offset);r=pair.length*.08
            other=engine(actual[target])
            dist=r-rays(other,points+d*r,-d)
            truth=r-rays(ref,points+d*r,-d)
            delta=np.where(np.isfinite(truth)&(abs(truth)<.5*r)&(abs(dist)<r),dist,0.)
            if abs(delta).max()<.002*pair.length:continue
            for j,v in zip([i,(i+1)%4,i+4],delta):
                if v and j>=4:steps.setdefault((key,j),[]).append(v*d*factor)
    if not steps:return
    for amount in (1.,.75,.5,.25):
        extra={}
        for (k,j),values in steps.items():
            spec=extra.setdefault(k,copy.deepcopy(records[k]))
            arr=spec.nodes if j<4 else spec.mids
            arr[j%4]=(np.array(arr[j%4])+amount*np.mean(values,axis=0)).tolist()
        yield extra


def optimize(project,row,faces,pairs,span,ref,mesh,actual,factor,info):
    validate=profile_guards(project,row,actual)
    old=validate(tr.util.concatenate([actual[k] for k in row['units']]))
    active=[p for p,x in zip(pairs,info) if not x['protected']]
    baseline=[x['baseline'] for x in info]
    base=aggregate(info,baseline)
    tests=[strip(p,faces,span,ref)[1] for p in pairs]
    attempts=[]
    out=dict(before=base,trials=attempts,existing=old)
    candidates=[]
    for params in [dict(lean=l,retain=w,sag=s,follow=f) for l,w,s,f in [
            (0.,0.,1.,1.),(.2,1.,1.,0.),(.2,1.,1.25,0.),(.2,1.,1.4,0.),
            (.3,1.,1.25,0.),(.12,1.,1.25,0.),(.2,.75,1.25,0.),(.2,1.,1.,1.)]]:
        attempt={'parameters':params}
        attempts.append(attempt)
        try:
            changes=regenerate(faces,active,factor,**params)
            if any(defects(s) for s in changes.values()):raise ValueError('folded extrusion')
            group=model_mesh(changes,actual,factor,row['units'])
            tree=engine(group)
            values=[test(tree) for test in tests]
            metrics=aggregate(info,values)
            attempt['metrics']=metrics
            if any(v['blocked']>b['blocked'] or v['lost']>b['lost'] for v,b in zip(values,baseline)):
                raise ValueError('new uncovered rays')
            if metrics['jump']>=base['jump']*.8 or metrics['p90']>base['p90']+.0002:
                raise ValueError('insufficient step reduction')
            if metrics['fit']>base['fit']*1.1+.0005:raise ValueError('local shape drift')
            attempt['score']=metrics['jump']+.3*metrics['p90']+.3*metrics['fit']
            candidates.append((attempt,changes,group,values))
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as err:
            attempt['rejected']=str(err)
    for attempt,changes,group,values in sorted(candidates,key=lambda q:q[0]['score']):
        try:
            extra=set(validate(group))-set(old)
            if extra:raise ValueError('new failures '+str(sorted(extra)))
            staged={k:model_mesh(changes,actual,factor,[k]) for k in changes}
            # Parallel overlapping lips may end at a genuine opening. Keep their endpoints.
            protected_pairs=[p for p,x in zip(pairs,info) if x['protected']]
            for extra_spec in rim_trials(faces,protected_pairs,changes,{**actual,**staged},factor,ref):
                if any(defects(s) for s in extra_spec.values()):continue
                new={**changes,**extra_spec}
                candidate=model_mesh(new,actual,factor,row['units'])
                candidate_tree=engine(candidate)
                v=[test(candidate_tree) for test in tests]
                if any(x['blocked']>y['blocked'] or x['lost']>y['lost'] for x,y in zip(v,baseline)):continue
                if any(x['jump']>y['jump']+.0005 or x['fit']>y['fit']+.0006
                       for x,y in zip(v,values) if x['jump'] is not None):continue
                if sum(x['jump'] or 0 for x in v)>=sum(x['jump'] or 0 for x in values):continue
                if set(validate(candidate))-set(old):continue
                rim={k:model_mesh(new,actual,factor,[k]) for k in extra_spec}
                try:topology({**actual,**staged,**rim},new)
                except ValueError:continue
                changes,group,values=new,candidate,v
                staged.update(rim)
                attempt['rim']=sorted(extra_spec)
                attempt['metrics']=aggregate(info,v)
                break
            # New directions and unrelated longitudinal and transverse grid sizes.
            tests2=[]
            for angle in [-22,22]:
                old2=[];new2=[]
                rt=engine(group)
                for p,desc in zip(pairs,info):
                    if desc['protected']:continue
                    risk,test,_=strip(p,faces,span,ref,61,137,angle)
                    if risk:continue
                    x,y=test(mesh),test(rt)
                    old2.append(x['jump']);new2.append(y['jump'])
                if old2:
                    tests2.append(dict(angle=angle,count=len(old2),before=float(np.mean(old2)),after=float(np.mean(new2))))
            attempt['verification']=tests2
            if not tests2 or any(z['after']>z['before']+.0005 for z in tests2):
                raise ValueError('oblique verification')
            attempt['volume']=topology({**actual,**staged},changes)
            for x,v in zip(info,values):x['candidate']=v
            out['chosen']=attempt['parameters']
            out['after']=attempt['metrics']
            return changes,staged,out
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as err:
            attempt['rejected']=str(err)
    return {},{},out


def export(project,folder,dest,meta,changed,actual,budget):
    from assembly import check
    from setback import check as edges_check
    from hybridfit.tracks import verify
    stage=dest/'candidate'
    stage.mkdir()
    original=tr.load(folder/'all.glb',force='scene',process=False)
    if len(actual)>budget:raise ValueError('budget exceeded')
    geom={}
    for name in original.graph.nodes_geometry:
        mat,key=original.graph[name]
        geom[name]=original.geometry[key].copy().apply_transform(mat)
    if set(geom)!=set(actual):raise ValueError('Unmatched scene')
    rows,ids=partition(project/'inventory',project/'plan.json')
    locked=verify(project,rows,ids,geom,folder/'all.glb')
    for k,sp in changed.items():
        item=meta['records'][k]
        meta['records'][k]=entry(sp,item['kind'],item['from_units'])
        geom[k]=actual[k]
    scene=tr.Scene()
    for k in meta['records']:scene.add_geometry(geom[k],geom_name=k,node_name=k)
    scene.export(stage/'all.glb')
    shutil.copyfile(folder/'units.json',stage/'units.json')
    shutil.copyfile(project/'plan.json',stage/'plan.json')
    write_records(stage,meta['records'],meta['game_units_per_source'])
    read,names=readback(stage)
    meshes=dict(zip(names,read,strict=True))
    if verify(project,rows,ids,geom,stage/'all.glb')!=locked:raise ValueError('track changed')
    volume=topology(meshes,changed)
    back=tr.Scene()
    for k,v in meshes.items():back.add_geometry(v,geom_name=k,node_name=k)
    back.export(stage/'readback.glb')
    before=check(project,folder/'all.glb',dest/'before',budget)
    after=check(project,stage/'all.glb',dest/'after',budget)
    sections=None
    if (project/'setbacks.json').exists():
        sections=edges_check(project,stage/'readback.glb',project/'setbacks.json',dest/'sections.json')
    return dict(volume=volume,locked_tracks=locked,baseline=before['flags'],
                flags=after['flags'],sections_passed=sections,readback=digest(stage/'readback.glb'),
                model=digest(stage/'all.glb'))

def run(project,model,dest,repair=False,budget=150):
    project,model,dest=map(Path,(project,model,dest))
    if model.name!='all.glb':raise ValueError('Use the authoring all.glb with its skin records')
    folder=model.parent
    dest.mkdir(parents=True,exist_ok=False)
    report=dict(source=digest(project/'input/mesh.npz'),model=digest(model),plan=digest(project/'plan.json'),
                xml=digest(folder/'skins.blocks.xml'),implementation=digest(Path(__file__)),parts=[],changed=[],status='scanning')
    def save():
        dump(dest/'seams.json',report)
    save()
    meta,actual,groups=inspect_data(project,folder)
    changed={}
    for group in groups:
        row,faces,pairs,span,ref,mesh=group
        info=score_pairs(*group[1:])
        folded={k:defects(f.sp) for k,f in faces.items() if defects(f.sp)}
        record=dict(name=row['name'],pairs=info,folded=folded)
        report['parts'].append(record)
        alarm=any(not x['protected'] and x['baseline']['jump']>.001 for x in info)
        record['alert']=bool(alarm or folded)
        if repair and record['alert'] and any(not x['protected'] for x in info):
            edits,staged,study=optimize(project,*group,actual,meta['game_units_per_source'],info)
            record['study']=study
            actual.update(staged)
            changed.update(edits)
        save()
    report['changed']=sorted(changed)
    report['status']='review' if any(g['alert'] for g in report['parts']) else 'no_trigger'
    if changed:
        result=export(project,folder,dest,meta,changed,actual,budget)
        report['validation']=result
        report['status']='candidate'
        if result['flags'] or result['sections_passed'] is False:report['status']='candidate_needs_review'
        if set(result['flags'])-set(result['baseline']):report['status']='rejected'
    save()
    print('seam check',report['status'],len(groups),'groups with pairs,',len(changed),'changed skins')
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ['project','model','dest']:parser.add_argument(arg,type=Path)
    parser.add_argument('--repair',action='store_true')
    parser.add_argument('--budget',type=int,default=150)
    args=parser.parse_args()
    result=run(**vars(args))
    if result['status'] in ('review','rejected','candidate_needs_review'):raise SystemExit(2)
