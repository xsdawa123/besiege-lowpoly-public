# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from pathlib import Path
from collections import defaultdict,Counter
import shutil
import numpy as np,trimesh as tr
from .codec import load,dump,existing,entry,write_records,sample,Spec,checked
from .band import band
from parts import partition,digest
import assembly

def inspectable(s,factor):
    """On planar sweeps, simplify coplanar cells only, keeping the sampled boundary."""
    u=checked(s)
    points,norm=u.grid()
    if (norm@norm[0,0]).min()<.99999:
        return sample(s,factor)
    top=u.machine(points+u.h*norm)/factor
    low=u.machine(points-u.h*norm)/factor
    # All generated bands have a straight transverse ruling.
    if not u.edges[1].straight or not u.edges[3].straight:return sample(s,factor)
    n=np.cross(top[0,1]-top[0,0],top[-1,0]-top[0,0])
    if np.linalg.norm(n)<1e-10:raise ValueError('degenerate sweep')
    # Use the same analytic normal at both endpoints to avoid numerical pinholes.
    q=np.asarray(s.nodes)
    p=np.stack([u.edges[0].raw(np.linspace(0,1,u.width+1)),u.edges[2].raw(np.linspace(1,0,u.width+1))]).astype(float)
    p[:,0]=q[[0,3]];p[:,-1]=q[[1,2]]
    shift=(top[0,0]-low[0,0])*.5
    shift=np.round(shift,6)
    V=np.stack([p/factor-shift,p/factor+shift])
    idx=np.arange(V.size//3).reshape(V.shape[:-1])
    faces=[]
    def strip(a,b):
        for x,y,X,Y in zip(a[:-1],a[1:],b[:-1],b[1:]):faces.extend([[x,y,X],[X,y,Y]])
    for layer in idx:strip(*layer)
    for side in [0,1]:strip(*idx[:,side,:])
    for end in [0,-1]:strip(*idx[:,:,end])
    z=tr.Trimesh(V.reshape(-1,3),faces,process=False)
    z.fix_normals()
    if not z.is_volume:raise ValueError('sweep topology')
    return z

def pack(folder,parts,rows,factor):
    folder.mkdir()
    bylayer=defaultdict(tr.Scene);combined=tr.Scene()
    labels=[];records={};mapping=defaultdict(list)
    for j,(mesh,label,sp,old) in enumerate(parts):
        key='part_%03d'%j
        labels.append(dict(label,node=key))
        for i in old:mapping[i].append(key)
        records[key]=entry(sp,label['kind'],old)
        for out in [combined,bylayer[label['layer']]]:
            out.add_geometry(mesh,geom_name=key,node_name=key)
    for k,sc in bylayer.items():
        if not k.isidentifier() or k=='all':raise ValueError('invalid layer')
        sc.export(folder/(k+'.glb'))
    combined.export(folder/'all.glb')
    dump(folder/'units.json',labels)
    err=write_records(folder,records,factor)
    newrows=[dict(row,units=list(dict.fromkeys(z for i in row['units'] for z in mapping[i]))) for row in rows]
    for path in [folder,folder.parent]:dump(path/'plan.json',newrows)
    return err

def project(root,model,dest,budget=150,factor=2.5,relative=.028):
    root,model,dest=map(Path,(root,model,dest))
    if not 0<factor or not 0<relative<.10:raise ValueError('factor or relative tolerance')
    rows,ids=partition(root/'inventory',model.with_name('plan.json') if model.with_name('plan.json').exists() else root/'plan.json')
    meta=load(model.with_name('units.json'))
    raw=np.load(root/'input/mesh.npz');t=raw['v'][raw['f']]
    scene=tr.load(model,force='scene')
    names=[a.get('node','part_%03d'%k) for k,a in enumerate(meta)]
    if set(names)!=set(scene.graph.nodes_geometry) or set(names)!={n for r in rows for n in r['units']}:raise ValueError('unmapped model')
    if model.with_name('skins.json').exists():
        old=load(model.with_name('skins.json'))
        if old.get('glb_sha256')!=digest(model):raise ValueError('model and controls do not match')
        if old['game_units_per_source']!=factor:raise ValueError('scale changes require resampling')
        specs={k:Spec(**a['spec']) for k,a in old['records'].items()}
    else:specs=existing(model,factor)
    groups=defaultdict(list);initial={}
    locks=load(root/'hybrid-lock.json') if (root/'hybrid-lock.json').exists() else []
    for label,k in zip(meta,names):
        mat,geom=scene.graph[k]
        mesh=scene.geometry[geom].copy().apply_transform(mat)
        owners=tuple(i for i,r in enumerate(rows) if k in r['units'])
        initial[k]=(mesh,label,specs[k],[k])
        groups[label['layer'],owners].append(k)
    from .tracks import verify,protected,track
    tracks=protected(root,rows,ids)
    baseline=verify(root,rows,ids,{k:a[0] for k,a in initial.items()},model)
    decisions=[];changes=[]
    for (layer,owners),members in groups.items():
        d=dict(group=list(owners),before=len(members),after=len(members),method='preserve')
        decisions.append(d)
        if tracks.intersection(owners) or any(track(initial[k][1].get('zone','')) for k in members):
            d['reason']='mandatory straight track';continue
        if any(k in locks for k in members):
            d['reason']='locked scope';continue
        if len(members)<2 or len(owners)!=1:
            d['reason']='single unit or shared between regions';continue
        src=t[ids==owners[0]]
        ref=np.concatenate([initial[k][0].triangles for k in members])
        if rows[owners[0]].get('role')=='nontrack_band' and all(initial[k][1]['kind'].startswith('prism') for k in members):
            axes=[]
            for k in members:
                sp=specs[k];u=checked(sp)
                p,n=u.grid()
                vec=u.linear@n[0,0]
                axes.append(vec/np.linalg.norm(vec))
            axis=axes[0]
            if min(abs(np.array(axes)@axis))>.9999:
                ext=np.array([[v.min(),v.max()] for v in [initial[k][0].vertices@axis for k in members]])
                if np.ptp(ext,axis=0).max()<1e-5:
                    try:
                        candidate,stat=band(src,ref,axis,ext.mean(0),factor,relative)
                        if len(candidate)<len(members):
                            q=[(inspectable(sp,factor),dict(layer=layer,zone=meta[names.index(members[0])]['zone'],kind=kind,color=0),sp,members) for sp,kind in candidate]
                            changes.append((members,q,d));d.update(method='band',after=len(q),metrics=stat)
                            continue
                    except ValueError as err:d['reason']=str(err)
        # Multi-piece source regions still need separate, complete connected components.
        m=tr.Trimesh(src.reshape(-1,3),np.arange(src.size//3).reshape(-1,3))
        if m.body_count>=len(members):
            d.setdefault('reason','component count exceeds potential savings');continue
        from .auto import choose
        try:
            candidate,stat=choose(m.apply_scale(factor),relative,len(members)-1)
            label=initial[members[0]][1]
            q=[(sample(sp,factor),dict(layer=layer,zone=label['zone'],kind=kind,color=0),sp,members) for sp,kind in candidate]
            if any(not mesh.is_volume for mesh,*_ in q):raise ValueError('invalid solid')
            changes.append((members,q,d));d.update(method='components',after=len(q),metrics=stat)
        except ValueError as err:d['reason']=str(err)
    from .guard import measure
    for members,q,d in changes.copy():
        rawscope=t[ids==d['group'][0]]
        before=np.concatenate([initial[k][0].triangles for k in members])
        after=np.concatenate([z[0].triangles for z in q])
        check=measure(rawscope,before,after)
        d['views']=check
        if not check['passed']:
            d.update(method='preserve',after=len(members),reason='local silhouette or depth regression')
    changes=[c for c in changes if c[2]['views']['passed']]
    dest.mkdir(exist_ok=False,parents=True)
    for key in ('input','source','inventory'):
        shutil.copytree(root/key,dest/key)
    for key in ('layers','interfaces','focus','regions','frame','notes'):
        if (root/(key+'.json')).is_file():shutil.copy2(root/(key+'.json'),dest)
    if baseline:dump(dest/'track-baseline.json',baseline)
    journal=[]
    def assemble(subset):
        skip={k for members,_,_ in subset for k in members}
        repl={members[0]:q for members,q,_ in subset}
        result=[]
        for k in names:
            if k not in skip:result.append(initial[k])
            if k in repl:result.extend(repl[k])
        return result
    # Trial in a separate project so that a rejected alternative cannot replace a reviewed GLB.
    active=changes.copy()
    while True:
        parts=assemble(active)
        trial=dest/('trial%d'%len(journal))
        err=pack(trial,parts,rows,factor)
        report=assembly.check(dest,trial/'all.glb',trial/'gate',budget)
        journal.append(dict(count=len(parts),flags=report['flags'],max_xml_error=err))
        if not report['flags']:break
        if not active or 'budget' in report['flags']:
            dump(dest/'rejected.json',dict(log=journal,decisions=decisions))
            raise ValueError('No feasible automatic solution, original preserved')
        _,_,refused=active.pop()
        refused.update(method='preserve',after=refused['before'],rejected=report['flags'])
    trial.rename(dest/'model')
    summary=dict(before=len(names),after=len(parts),budget=budget,base_sha256=digest(model),output_sha256=digest(dest/'model/all.glb'),trials=journal,decisions=decisions)
    dump(dest/'hybrid.json',summary)
    print('HYBRID',len(names),'->',len(parts),'verified geometry',dest/'model')
    return summary
