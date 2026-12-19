# Besiege LowPoly | Copyright (c) 2026 xsd
"""New-build loop. Inputs: original mesh and a measured AI blockout. Never reads a reference."""
from pathlib import Path
import numpy as np,sys,copy,hashlib,itertools,os
import trimesh as tr
from hybridfit.codec import load,dump,Spec,entry,write_records,sample,checked
from parts import digest
from residual import readback
from arcfit import discover,metrics,adjacent
from cast_replay import fit,combine,model
from roof_fit import inspect,fit_cover,height,top_cover
from optics import raw_mesh,score,assess
import rolling
from assembly_rays import probes,bottom

def component_graph(g):
    import networkx as nx, manifold3d as md
    graph=nx.Graph();graph.add_nodes_from(g)
    shapes={}
    for name,m in g.items():
        shapes[name]=md.Manifold(md.Mesh(m.vertices.astype('f'),m.faces.astype('uint32')))
        if shapes[name].status()!=md.Error.NoError:raise ValueError('non-manifold '+name)
    names=list(g)
    bounds=np.array([g[k].bounds for k in names])
    for a,b in zip(*np.where(np.triu(np.all(bounds[:,None,0]<bounds[None,:,1],2)&np.all(bounds[:,None,1]>bounds[None,:,0],2),1))):
        i,j=names[a],names[b]
        if (shapes[i]^shapes[j]).volume()>min(g[i].volume,g[j].volume)*1.e-9:graph.add_edge(i,j)
    return dict(components=sorted([sorted(x) for x in nx.connected_components(graph)],key=len,reverse=True),
                links=sorted([sorted(e) for e in graph.edges]))

def stable_edges(sp):
    # A straight edge opposite a curved edge can have a nominally zero
    # midpoint offset. The Unity dot test then depends on float rounding.
    from dataclasses import replace
    u=checked(sp)
    if not u.quad or sum(not e.straight for e in u.edges)!=1:return sp
    q=np.asarray(sp.nodes,float);m=np.array(sp.mids,float)
    center=(q+np.roll(q,-1,axis=0))/2
    k=next(i for i,e in enumerate(u.edges) if not e.straight)
    j=(k+2)%4;v=m[k]-center[k]
    m[j]=center[j]+.001*v/np.linalg.norm(v)
    new=replace(sp,mids=m)
    if not checked(new).edges[j].straight:raise ValueError('precision hazard')
    return new

def author(p,src,cfg):
    import importlib.util
    groups=copy.deepcopy(cfg['roles']);f=cfg['factor']
    records={}
    def insert(units):
        for name,(sp,kind) in units.items():
            if name in records:raise ValueError('duplicate '+name)
            records[name]=entry(stable_edges(sp),kind,[name])
    for module in cfg['modules']:
        path=src/(module+'.py')
        desc=importlib.util.spec_from_file_location(module,path)
        spec=importlib.util.module_from_spec(desc);desc.loader.exec_module(spec)
        insert(spec.build())
    if 'running_gear' in cfg:
        gr=cfg['running_gear'].get('groups') or rolling.groups(p)
        insert(rolling.wheels(p,gr,f,cfg['running_gear'].get('body_half')))
        groups.update(gr)
    all_ids=set(range(len(load(p/'input/input.json')['groups'])))
    ids=[i for q in groups.values() if q!='remaining' for i in q]
    if len(set(ids))!=len(ids) or set(ids)-all_ids:raise ValueError('ambiguous raw groups')
    for key in groups:
        if groups[key]=='remaining':groups[key]=sorted(all_ids-set(ids));ids.extend(groups[key])
    if len(ids)!=len(all_ids):raise ValueError('unassigned source')
    labels={k:dict(node=k,kind=v['kind'],layer=cfg['layers'][k.split('_')[0]],role=k.split('_')[0]) for k,v in records.items()}
    for k,owner in cfg.get('owner',{}).items():
        labels[k].update(role=owner,layer=cfg['layers'][owner])
    if set(groups)!=set(v['role'] for v in labels.values()):raise ValueError('role mismatch')
    return dict(records=records,game_units_per_source=f),labels,groups

def export(folder,data,labels,groups):
    folder.mkdir()
    rec=data['records'];f=data['game_units_per_source']
    drift=write_records(folder,rec,f)
    geo=dict(zip(*readback(folder)[::-1],strict=True))
    scene=tr.Scene()
    layers={k:labels[k]['layer'] for k in geo}
    for layer in sorted(set(layers.values())):
        scene.graph.update(frame_to='layer.'+layer,frame_from=scene.graph.base_frame,matrix=np.eye(4))
    for k,m in geo.items():scene.add_geometry(m,node_name=k,geom_name=k,parent_node_name='layer.'+layers[k])
    scene.export(folder/'all.glb')
    save=load(folder/'skins.json');save['layers']=layers;save['glb_sha256']=digest(folder/'all.glb');dump(folder/'skins.json',save)
    dump(folder/'units.json',[dict(labels[k],kind=rec[k]['kind']) for k in rec])
    dump(folder/'plan.json',[dict(name=k,select=dict(group=v),units=[n for n in geo if labels[n]['role']==k]) for k,v in groups.items()])
    graph=component_graph(geo)
    dump(folder/'contacts.json',graph)
    return geo,dict(count=len(rec),drift=drift,detached=graph['components'][1:],sha=digest(folder/'skins.json'))

def roof_target(geo,a,ref):
    k,_,zone=top_cover(geo,a)
    m=geo[k];start,end=zone.bounds[1::2]
    x=np.linspace(a.mid-m.extents[0]*.29,a.mid+m.extents[0]*.29,35)
    z=np.linspace(start,end,101)
    y=np.nanmedian(height(ref,x,z[:,None]),axis=1)
    ok=np.isfinite(y)
    for _ in range(4):
        if ok.sum()<.35*len(z):raise ValueError('roof missing samples')
        coeff=np.polyfit(z[ok],y[ok],2)
        ok&=abs(y-np.polyval(coeff,z))<.01*a.size
    x0,x1=[np.max(abs(m.vertices[abs(m.vertices[:,2]-u)<m.extents[2]*.08,0]-a.mid)) for u in m.bounds[:,2]]
    return start,end,x0,x1,coeff

def state(a,geo,ref,cover):
    m=metrics(a.actual(),a.order)
    v,w=adjacent(a.actual())
    m['lower_dy']=float(abs(v[:,:,0,1]-w[:,:,0,1]).max())
    m['span']=float(a.size)
    flags=[]
    for k,limit in [('step_max',.00012*a.size),('vertex_angle_max',1.5),('lower_dy',.0015*a.size)]:
        if m[k]>limit:flags.append(k)
    if m['overlap_min']<=0:flags.append('open')
    if cover:
        r=inspect(geo,a,ref)
        m['plate']=r
        if r['max_penetration']>0 or r['exposed'] or r['p95']>.014*a.size or r['valid']<500:flags.append('roof')
    return dict(metrics=m,issues=flags)

def log(path,obj):
    dump(path/'history.json',obj)
    print(path,obj['steps'][-1],flush=True)

def run(p,src,out,budget=150):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return iterate(p,src,out,budget)

def iterate(p,src,out,budget):
    import structure
    cfg=load(src/'layout.json')
    ledger=structure.verify(p,budget,cfg=cfg)
    if out.exists():raise FileExistsError(out)
    if load(p/'input/input.json')['hash']!=cfg['obj_hash']:raise ValueError('measure a new authoring plan for this source')
    if not cfg.get('probes'):raise ValueError('register source aperture or feature probes')
    manifest={str(f):digest(f) for f in [p/'input/mesh.npz',src/'layout.json',*[src/(s+'.py') for s in cfg['modules']]]}
    if cfg.get('detail_checks') or cfg.get('workflow')==6:
        inv = p/'inventory'
        index = load(inv/'inventory.json')
        if index['mapping']!=digest(inv/'faces.npz') or index['source']!=digest(p/'input/mesh.npz'):
            raise ValueError('Stale detail inventory')
        manifest.update({str(x):digest(x) for x in (inv/'inventory.json',inv/'faces.npz')})
    manifest.update({str(x):digest(x) for x in Path(__file__).parent.rglob('*.py')})
    report=dict(inputs=manifest,steps=[],status='incomplete');steps=report['steps']
    data,labels,groups=author(p,src,cfg)
    if len(data['records'])>budget:raise ValueError('skin budget '+str(len(data['records'])))
    structure.assign(ledger,labels)
    structure.verify(p,budget,cfg=cfg)
    import local_review
    if local_review.active(p):
        local_review.validate(p,ledger)
        from tempfile import mkdtemp
        report_path=Path(mkdtemp(prefix=out.name+'.local-',dir=out.parent))
        local_review.stage(p,ledger,data['records'],data['game_units_per_source'],report_path)
        report['local_review']=report_path.name
    out.mkdir(exist_ok=False)
    base,info=export(out/'base',data,labels,groups)
    steps.append(dict(stage='readback',**info));log(out,report)
    focus=cfg['focus'];ref=raw_mesh(p,groups[focus])
    srcmesh=raw_mesh(p)
    f=cfg['factor']
    def arcs(meta):
        return [a for a in discover(meta,labels) if all(labels[k]['role']==focus for k in a.pos+a.neg)]
    panels=arcs(data)
    proposal=base.copy()
    removed=[]
    if len(panels)==2 and all(a.stacked for a in panels):
        data,removed=combine(data,panels)
        panels=arcs(data)
        for k in removed:del proposal[k]
        for a in panels:proposal.update({k:model(a.specs[k],f) for k in a.pos+a.neg})
        steps.append(dict(stage='merge',removed=removed));log(out,report)
    if len(panels)!=1:raise ValueError('unmatched surface topology, inspect raw segmentation')
    a=panels[0]
    integral=cfg.get('integral_cap')
    if integral is not None:
        if cfg.get('cover_required',True) or not cfg.get('continuous_strips') or not cfg.get('feature_strips'):
            raise ValueError('integral cap needs measured continuous and feature strips, no add-on plate')
        roof=None
    else:
        try:roof=roof_target(proposal,a,ref)
        except ValueError as e:
            if str(e)!='no centered cover' or cfg.get('cover_required',True):raise
            roof=None
    from detail_review import check as detail_check, shell_checks
    def details(g, state):
        if cfg.get('detail_checks') or cfg.get('workflow')==6:
            with np.load(p/'inventory/faces.npz') as mapping:
                result = detail_check(srcmesh,g,mapping,cfg,'formation')
            state['details'] = result
            state['issues'].extend(result['issues'])
        state['interior'] = shell_checks(srcmesh,g,cfg.get('interior_paths',[]),'formation',p)
        state['issues'].extend('interior:'+k for k,v in state['interior'].items() if v['failed'])
    initial=state(a,proposal,ref,roof)
    details(proposal,initial)
    initial['radial']=bottom(a,proposal,ref)
    initial['probes']=probes(srcmesh,tr.util.concatenate(list(proposal.values())),cfg['probes'])
    initial['issues'].extend(v['name'] for v in initial['probes'] if v['failed'])
    from join_check import gate,relief_gate,crown_gate,section_gate
    from wall_check import wall_gate
    from arcfit import datum_gate
    datum=cfg.get("lower_datum")
    datum_gate(a,datum,initial)
    from support_check import support_gate, cap_region
    pad_cfg = cfg.get("support_band")
    pad = dict(pad_cfg) if pad_cfg is not None else None
    pad_ref = raw_mesh(p,pad.pop("groups")) if pad is not None else None
    support_gate(proposal,pad_ref,pad,initial)
    walls=list(cfg.get('wall_regions', []))
    if "cap_sweep" in cfg:
        walls.append(cap_region(a,**cfg["cap_sweep"]))
    strips=cfg.get('continuous_strips', [])
    features=cfg.get('feature_strips', [])
    crown_gate(proposal,a,integral,initial)
    wall_gate(proposal,walls,initial)
    section_gate(proposal,cfg.get('section_joins',[]),initial)
    gate(proposal,strips,initial)
    relief_gate(proposal,srcmesh,features,initial)
    def check_region(arc,g,m):
        details(g,m)
        support_gate(g,pad_ref,pad,m)
        datum_gate(arc,datum,m)
        crown_gate(g,arc,integral,m)
        wall_gate(g,walls,m)
        section_gate(g,cfg.get('section_joins',[]),m)
        gate(g,strips,m)
        relief_gate(g,srcmesh,features,m)
        m['radial']=bottom(arc,g,ref,a)
        for last,t in zip(initial['radial'],m['radial']):
            if t['missing'] or t['p95']>last['p95']+.005*a.size or t['mean']>last['mean']+.002*a.size:m['issues'].append(t['region'])
        m['probes']=probes(srcmesh,tr.util.concatenate(list(g.values())),cfg['probes'])
        for v in m['probes']:
            if v['failed']:m['issues'].append(v['name'])
    steps.append(dict(stage='cross-part',**initial));log(out,report)
    opts=[]
    order=np.arange(len(a.order))%2
    variants=[(q,l,w) for l,w in ((.6,7.),(.6,7.),(.35,1.),(1.,1.)) for q in (1-order,order,a.order)]
    # If dense lower profiles reject standard proposals, retry at the
    # same game scale. Keep all original readback and source gates.
    retry_datum = "datum" in initial["issues"]
    if retry_datum:
        variants.insert(0,(a.order,0.,0.))
    standard=len(variants)
    variants.extend((q,.7,7.) for q in (order,1-order))
    seen=set()
    if not initial['issues'] and not removed:opts.append((0,'base',data))
    for index,(o,level,anchor) in enumerate(variants):
        rim_weight=0.
        if index>=standard:
            if opts or not any('lower' in r.get('after',{}).get('issues',[]) for r in steps):break
            rim_weight=20.
        tag=(tuple(o),level,index<3,rim_weight)
        if tag in seen:continue
        seen.add(tag)
        if len(opts)>1 or (opts and opts[0][1]=='base'):break
        name='pass'+str(index+1)
        trial=dict(stage=name,order=o,level=level,anchor=anchor,rim_weight=rim_weight)
        steps.append(trial)
        try:
            sched=[(o,32,2.3),(o,30,4.) if rim_weight else (o,28,3.5)]

            if removed:sched.insert(0,(o,22,1.))
            if retry_datum and index==0:
                specs=a.fit_datum(datum["height"], tolerance=datum["max_error"]/a.size/8)
                trace=[dict(method="lower_datum")]
            else:
                specs,trace=fit(data,labels,a,roof,sched,level,ref,anchor,rim_weight)
            trial['trace']=trace
            if index<3 and not (retry_datum and index==0):
                # Try a second correction but shorten it if the rim, shoulder or seam regresses.
                mid=copy.deepcopy(data)
                for k,sp in specs.items():mid['records'][k]=entry(sp,'coons',[k])
                prev,=arcs(mid)
                more=prev.optimize(o,16,3.35,roof,level,ref,anchor)
                for k,sp in more.items():mid['records'][k]=entry(sp,'coons',[k])
                extra,=arcs(mid)
                stepsizes=[]
                trial['line_search']=stepsizes
                for amount in (1.,.5,.25,0.):
                    item=dict(fraction=amount)
                    stepsizes.append(item)
                    try:
                        temp=prev.make(prev.q+(extra.q-prev.q)*amount,prev.t+(extra.t-prev.t)*amount,o)
                        for k,sp in temp.items():mid['records'][k]=entry(sp,'coons',[k])
                        cur,=arcs(mid)
                        hit={**proposal,**{k:model(sp,f) for k,sp in temp.items()}}
                        check=state(cur,hit,ref,None)
                        item.update(check)
                        if check['issues']:continue
                        check_region(cur,hit,check)
                        item.update(check)
                        if not check['issues']:
                            specs=temp
                            item['chosen']=True
                            break
                    except (ValueError,RuntimeError) as e:item['error']=str(e)
            g={**proposal,**{k:model(sp,f) for k,sp in specs.items()}}
            if roof:
                k,sp=fit_cover(g,a,ref)
                specs[k]=sp;g[k]=model(sp,f)
            nxt=copy.deepcopy(data)
            for k,sp in specs.items():
                if labels[k]['role']!=focus:raise ValueError('changes outside shell')
                nxt['records'][k]=entry(sp,'coons',[k])
            arc,=arcs(nxt)
            s=state(arc,g,ref,roof)
            trial.update(s)
            if s['issues']:raise ValueError('geometry '+','.join(s['issues']))
            actual,result=export(out/name,nxt,labels,groups)
            trial.update(result)
            if result['detached']:raise ValueError('disconnected')
            trial['after']=state(arc,actual,ref,roof)
            check_region(arc,actual,trial['after'])
            if trial['after']['issues']:raise ValueError('roundtrip')
            v=score(srcmesh,ref,[tr.util.concatenate(list(m.values())) for m in [base,actual]],'formation',156,4)
            trial['visible']=v['summary']
            trial['direction_losses']=[dict(eye=row['eye'],before=row['iou'][0],after=row['iou'][1])
                                       for row in v['views'] if row['iou'][1]<row['iou'][0]]
            if trial['direction_losses'] and cfg.get('workflow')==6:
                raise ValueError('source silhouette regressed in a sampled direction')
            x,y=v['summary']
            trial['regression']=assess(x,y,a.size)
            if trial['regression']['failed']:raise ValueError('source loss')
            m=s['metrics']
            quality=(y['mean']+.25*y['p95'])/a.size-.4*y['iou']+.001*m['vertex_angle_max']+m['step_max']/a.size
            opts.append((quality,name,nxt))
        except (ValueError,RuntimeError,FloatingPointError) as e:trial['failed']=str(e)
        log(out,report)
        if opts and 'failed' not in trial and not trial['regression']['worse'] and trial['metrics']['vertex_angle_max']<1.35:break
    if not opts:
        report['status']='review';dump(out/'history.json',report)
        raise ValueError('No eligible result. See history.json')
    _,name,chosen=min(opts,key=lambda t:t[0])
    geo,end=export(out/'selected',chosen,labels,groups)
    structure.replay(p,ledger,geo,out/'selected')
    report['feature_issues']=load(out/'selected/landmarks.json')['issues']
    final=state(arcs(chosen)[0],geo,ref,roof)
    check_region(arcs(chosen)[0],geo,final)
    if 'running_gear' in cfg:
        from scipy.spatial.distance import cdist
        tracks=[k for k in labels if labels[k]['role']=='track']
        belts=len(groups['track'])
        expected={f'track_{i}_{part}{j}' for i in range(belts) for part in ('straight','end') for j in (0,1)}
        if set(tracks)!=expected:raise ValueError('need four independent skins per measured belt')
        nodes=[np.array(chosen['records'][k]['spec']['nodes']) for k in tracks]
        distance=min(cdist(i,j).min() for i,j in itertools.combinations(nodes,2))
        report['track']={'belts':belts,'count':len(tracks),'min_corner_distance':distance}
        if distance<.0065:raise ValueError('belt connection points')
    if end['detached'] or final['issues']:raise ValueError('final contact or profile')
    if any(digest(Path(k))!=v for k,v in manifest.items()):raise ValueError('changed input')
    report.update(status='sealed',selected=name,final=final,output=end)
    dump(out/'history.json',report)
    print(name,end,flush=True)
