"""Multi-group curved shell replay. Use only the supplied source, one save and its matching mapping."""
from pathlib import Path
from dataclasses import replace,asdict
import numpy as np, copy, sys
from hybridfit.codec import Spec,load,dump,checked,entry,sample,write_records
from arcfit import discover,metrics,patch,length,adjacent
from roof_fit import top_cover,fit_cover,inspect,height
from relief import meshes,partition,digest,tr

def new_arc(data,labels):
    return list(discover(data,{k:labels[k] for k in data['records']}))
def combine(data,arcs):
    lower,upper=sorted(arcs,key=lambda x:x.q[:,:,1].mean())
    if len(lower.pos)!=len(upper.pos):raise ValueError('mismatched strips')
    q=lower.q.copy();q[:,[2,3,6]]=upper.q[:,[2,3,6]]
    for j,t,b in [(5,1,2),(7,0,3)]:
        if np.max(length(upper.q[:,t]-lower.q[:,b]))>.09*lower.size:raise ValueError('disjoint bands')
        q[:,j]=(upper.q[:,t]+lower.q[:,b])*.5
    order=lower.order*0
    specs=lower.make(q,(upper.t+lower.t)/2,order)
    merged=copy.deepcopy(data)
    for k,sp in specs.items():merged['records'][k]=entry(sp,'coons',[k])
    for k in upper.pos+upper.neg:del merged['records'][k]
    return merged,upper.pos+upper.neg

def model(sp,f):
    m=sample(sp,f)
    if m.volume<0:m.invert()
    if not m.is_volume:raise ValueError('invalid geometry')
    # Rotating normals on a dome may exceed 90 degrees. Check each local cap orientation.
    u=checked(sp);p,n=u.grid()
    for sign in [1,-1]:
        a=u.machine(p+sign*u.h*n)
        b=u.machine(p+n)-u.machine(p)
        v=np.cross(a[1:,:-1]-a[:-1,:-1],a[:-1,1:]-a[:-1,:-1])
        if np.any((v*b[:-1,:-1]).sum(-1)<=0):raise ValueError('reversed cap')
    return m
def prepare(root):
    d=root/'original';data=load(d/'skins.json')
    labels={u['node']:u for u in load(d/'units.json')}
    geo=meshes(d/'readback.glb');rows,ids=partition(root/'inventory',root/'plan.json')
    arcs=new_arc(data,labels);removed=[]
    initial=[dict(stacked=x.stacked,chain=x.pos+x.neg,**metrics(x.actual(),x.order)) for x in arcs]
    if len(arcs)==2 and all(a.stacked for a in arcs):
        data,removed=combine(data,arcs)
        arcs=new_arc(data,labels)
    if len(arcs)!=1:raise ValueError('need one symmetric shell or two matching bands')
    a=arcs[0];proposal=geo.copy()
    if removed:
        proposal.update({k:model(a.specs[k],a.f) for k in a.pos+a.neg})
    k,_,zone=top_cover(proposal,a)
    ids0=[j for j,row in enumerate(rows) if set(row['units']).intersection([k,*a.pos,*a.neg])]
    raw=np.load(root/'input/mesh.npz')
    ref=tr.Trimesh(raw['v'],raw['f'][np.isin(ids,ids0)],process=False)
    plate=geo[k];start,end=zone.bounds[1::2]
    x=np.linspace(a.mid-plate.extents[0]*.29,a.mid+plate.extents[0]*.29,35)
    z=np.linspace(start,end,100)
    y=np.nanmedian(height(ref,x,z[:,None]),axis=1)
    ok=np.isfinite(y)
    for _ in range(4):
        coeff=np.polyfit(z[ok],y[ok],2)
        ok&=abs(y-np.polyval(coeff,z))<.01*a.size
    x0,x1=[np.max(abs(plate.vertices[abs(plate.vertices[:,2]-u)<plate.extents[2]*.08,0]-a.mid)) for u in plate.bounds[:,2]]
    roof=start,end,x0,x1,coeff
    return data,labels,geo,rows,a,removed,ref,roof,initial

def fit(data,labels,a,roof,schedule,level=1.,source=None,anchor=1.,rim_weight=0.):
    state=copy.deepcopy(data)
    results=[]
    for order,iterations,weight in schedule:
        S=a.optimize(order,iterations,weight,roof,level,source,anchor,rim_weight)
        for k,sp in S.items():state['records'][k]=entry(sp,'coons',[k])
        a=new_arc(state,labels)[0]
        results.append(metrics(a.actual(),a.order))
    return S,results



def windows(root,rows,geo):
    import interfaces as I
    tests=[]
    for grid,config in [(1,root/'interfaces.json'),(2,root/'audit/fine.json')]:
        for i,c in enumerate(load(config)):
            path=root/f'audit/x{grid}/{i}.npz'
            src=np.load(path)['src']
            group=[geo[k].triangles for j in sorted(c['parts']) for k in rows[j]['units'] if k in geo]
            tests.append(dict(grid=grid,**I.compare(src,I.project(np.concatenate(group),c),c)[0]))
    return tests

def verify_union(geo,records,f):
    # Unity tessellates flat faces. Rebuild planar prisms from their own saved controls
    # only for the boolean test, verifying both directions of the surface first.
    geom=geo.copy();worst=0.
    for k,item in records.items():
        if k not in geo or item['kind']!='prism4' or item['curved_edges']:continue
        sp=Spec(**item['spec']);u=checked(sp);p,n=u.grid()
        d=u.linear.astype(float)@n[0,0].astype(float)*u.h
        q=np.array(sp.nodes)
        hull=tr.convex.convex_hull(np.vstack([q+d,q-d])/f)
        m=geo[k]
        err=max(tr.proximity.closest_point_naive(hull,np.vstack([m.vertices,m.triangles_center]))[1].max(),
                tr.proximity.closest_point_naive(m,np.vstack([hull.vertices,hull.triangles_center]))[1].max())
        if err>1e-5:continue
        worst=max(worst,err);geom[k]=hull
    union=tr.boolean.union(list(geom.values()),engine='manifold')
    if not union.is_volume or union.body_count!=1:
        raise ValueError('topology '+str([(float(m.volume),m.bounds.round(3).tolist()) for m in union.split(only_watertight=False)][:4]))
    return dict(volume=union.volume,components=union.body_count,max_planar_error=worst)


def form(root,out):
    from residual import readback
    from hybridfit.tracks import protected
    from seams import topology
    root=Path(root);out=Path(out);out.mkdir(exist_ok=False)
    data,labels,g,rows,a,removed,ref,roof,initial=prepare(root)
    old=load(root/'original/skins.json')['records']
    before=inspect(g,a,ref) if not removed else None
    report=dict(source=load(root/'origin.json'),before=initial,cover_before=before,removed=removed,trials=[],
                interfaces=digest(root/'interfaces.json'),inputs=digest(root/'original/skins.blocks.xml'))
    report['original_windows']=windows(root,rows,g)
    _,ids=partition(root/'inventory',root/'plan.json')
    frozen={k for j in protected(root,rows,ids) for k in rows[j]['units']}
    def save():dump(out/'report.json',report)
    save()
    if before and before['exposed']==0 and before['max_penetration']<=0 and initial[0]['vertex_angle_max']<=1.0 and initial[0]['overlap_min']>0 and initial[0]['step_max']<=.0001*a.size:
        report.update(status='unchanged',count=len(g),locked=len(frozen),volume=verify_union(g,old,a.f));save()
        print(out,'unchanged',flush=True);return
    candidates=[]
    order=np.arange(len(a.pos))%2
    for index in [0,2,7,8,9,10,11,12,13]:
        trial_no=index%7
        o=[1-order,order,a.order,a.order,1-order,1-order,1-order][trial_no]
        if candidates and (index!=8 or len(candidates)>1):break
        if trial_no in [2,3] and removed:continue
        level=[1.,1.,1.,1.,.4,.15,0.][trial_no]
        trial=dict(order=o,level=level,normal_fit=index<7)
        report['trials'].append(trial)
        try:
            schedule=[(o,36,2.5),(o,30,3.)]
            if trial_no in [2,3]:schedule=[(o,20,[.7,1.5][trial_no-2])]
            if removed:schedule.append((o,25,2.))
            specs,history=fit(data,labels,a,roof,schedule,level,ref if index<7 else None)
            trial['steps']=history
            m=history[-1]
            geo={**g,**{k:model(s,a.f) for k,s in specs.items()}}
            for k in removed:del geo[k]
            k,plate=fit_cover(geo,a,ref)
            specs[k]=plate;geo[k]=model(plate,a.f)
            if set(specs).intersection(frozen) or set(removed).intersection(frozen):raise ValueError('track changed')
            top=inspect(geo,a,ref)
            trial['cover']=top
            if top['exposed'] or top['max_penetration']>0 or top['p95']>.014*a.size:raise ValueError('cover')
            if m['overlap_min']<=0 or m['step_max']>.00012*a.size or m['vertex_angle_max']>1.5:raise ValueError('join')
            trial['windows']=windows(root,rows,geo)
            if any(v['flags'] for v in trial['windows']):raise ValueError('assembly')
            trial['volume']=verify_union(geo,{k:v for k,v in data['records'].items() if k not in specs},a.f)
            score=m['vertex_angle_max']+m['step_max']*4000/a.size+top['p95']*65/a.size
            trial['score']=score
            candidates.append((score,specs,trial))
        except (ValueError,RuntimeError) as e:
            trial['rejected']=str(e)
        print(out,trial.get('rejected','valid'),trial.get('score'),flush=True)
        save()
    if not candidates:raise ValueError('no valid candidate')
    _,specs,chosen=min(candidates,key=lambda x:x[0])
    records=data['records']
    for k,sp in specs.items():
        records[k]=entry(sp,'coons',[k]);labels[k]['kind']='coons'
    for k in frozen:assert old[k]==records[k]
    for row in rows:row['units']=[k for k in row['units'] if k in records]
    stage=out/'candidate';stage.mkdir()
    dump(stage/'plan.json',rows);dump(stage/'units.json',[labels[k] for k in records])
    report['drift']=write_records(stage,records,a.f)
    meshes0,names=readback(stage);actual=dict(zip(names,meshes0))
    report['volume']=verify_union(actual,records,a.f)
    report['windows']=windows(root,rows,actual)
    report['cover_after']=inspect(actual,a,ref)
    arc=new_arc(data,labels)[0];report['after']=metrics(arc.actual(),arc.order)
    if any(v['flags'] for v in report['windows']) or report['cover_after']['exposed']:raise ValueError('roundtrip')
    scene=tr.Scene()
    for k,m in actual.items():
        if k not in specs and not np.array_equal(g[k].vertices.astype('f'),m.vertices.astype('f')):raise ValueError('unchanged geometry drift '+k)
        scene.add_geometry(m,node_name=k,geom_name=k)
    scene.export(stage/'readback.glb')
    report.update(status='geometry_only',count=len(actual),locked=len(frozen),changed=sorted(specs),result=digest(stage/'readback.glb'))
    chosen['selected']=True;save()
    print(out,'ok',report['after'],flush=True)
if __name__=='__main__':form(*sys.argv[1:])
