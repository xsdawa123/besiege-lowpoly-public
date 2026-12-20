# Besiege LowPoly | Copyright (c) 2026 xsd
"""Generate free-rim and display-normal trials without changing the protected network."""
from collections import defaultdict
import numpy as np
import trimesh as tr
from hybridfit.codec import sample
from contour_guard import frame,select,sphere,axis_fan
from optics import project
from ray_budget import masks,choose
import normal_trials
import profile_repair


def permitted(specs,records,cfg):
    allow=cfg.get('repair_panels',[])
    protected=set(cfg.get('locked_panels',[]))
    protected.update(row[side][0] for row in cfg.get('seams',[]) for side in ('a','b'))
    if not isinstance(allow,list) or not allow or not all(isinstance(k,str) for k in allow):
        raise ValueError('Specify eligible free-rim panels first')
    if set(allow)-set(specs) or protected&set(allow):
        raise ValueError('Unknown, locked or registered seam panel')
    if any(len(specs[k].nodes)!=4 or specs[k].mask or records[k]['kind'] not in ('curve','prism4') for k in allow):
        raise ValueError('Only reviewed four-sided skins are eligible')
    return set(allow)


def variants(specs,geo,records,source,report,eligible,factor):
    cuts=profile_repair.propose(specs,geo,records,source,report['cuts'],eligible,factor,
                              amplitudes=(.35,.8,1.2,1.65),alternatives=10)
    cuts+=profile_repair.propose(specs,geo,records,source,report['cuts'],eligible,factor)
    seen=set()
    by_edge=defaultdict(list)
    for p,v in cuts:
        identity=(v['part'],np.vstack((p.nodes,p.mids)).round(6).tobytes())
        if identity in seen:continue
        seen.add(identity)
        by_edge[v['part'],v['edge']].append((p,v))
    pool=[]
    for group in by_edge.values():
        ids={0,1,len(group)-2,len(group)-1,min(range(len(group)),key=lambda i:group[i][1]['step'])}
        pool.extend(row for i,row in enumerate(group) if i in ids)
    import band_fit
    light=band_fit.propose(specs,geo,records,source,report['shading']['jumps'],eligible,factor)
    by_panel=defaultdict(list)
    for p,v in light:by_panel[v['part']].append((p,v))
    for group in by_panel.values():
        pool.extend(sorted(group,key=lambda x:-x[1]['gain'])[:3])
    return pool


def training_views(source,geo,key,pixels):
    if pixels<100:raise ValueError('Insufficient resolution')
    axes,_=frame(source.triangles)
    eyes=np.vstack((axes,select(source.triangles,axes,key,count=4),
                    sphere(12,key+'/coverage')@axes,axis_fan(axes,key,2)))
    bounds=np.stack([source.bounds]+[m.bounds for m in geo.values()])
    box=np.array([bounds[:,0].min(0),bounds[:,1].max(0)])
    for eye in eyes:
        yield project(box,eye,pixels,2*np.linalg.norm(box[1]-box[0]))


def select_trials(data,pool,cuts,exclude=()):
    def value(v):
        if v.get('type')=='normal':
            return min(80,v['gain'])*.25+5*v['closed']
        return v['gain']+v['closed']+sum(200 for i in v['targets'] if cuts[i]['kind']=='miss')
    return choose(data,[value(v) for _,v in pool],exclude=exclude)


def propose(root,specs,geo,records,cfg,factor,key,*,views=None):
    from optics import raw_mesh
    from flowlines import screen
    from curve_review import corner_mesh
    from parts import digest
    allow=permitted(specs,records,cfg)
    mesh=raw_mesh(root)
    report=screen(mesh,tr.util.concatenate(list(geo.values())),geo,records)
    if cfg.get('corner_normals_sha256'):
        path=root/'input/corner_normals.npy'
        if digest(path)!=cfg['corner_normals_sha256']:raise ValueError('Stale source normals')
        mesh=corner_mesh(mesh,np.load(path,allow_pickle=False))
    pool=variants(specs,geo,records,mesh,report,allow,factor)
    if not pool:return specs,dict(reason='No compatible trial')
    if views is None:views=training_views(mesh,geo,key,400)
    trial=[(v['part'],sample(p,factor)) for p,v in pool]
    data=list(masks(mesh,geo,trial,views))
    rejected=[]
    blocked=set()
    # A withdrawn panel can expose an entirely different neighbour. Resolve the
    # original simultaneous union constraints again, never subtract a patch
    # from the winning batch and assume that the other silhouettes still hold.
    while True:
        ids=list(select_trials(data,pool,report['cuts']['runs'],exclude=sorted(blocked)))
        if not ids or blocked.intersection(ids):
            if rejected:
                return specs,dict(rejected[-1],attempts=rejected)
            return specs,dict(reason='No eligible combination',selected=[],trials=len(pool))
        chosen,log=preflight(mesh,specs,geo,records,cfg,factor,key,pool,ids,len(data),report)
        if not log.get('veto'):
            return chosen,dict(log,attempts=rejected)
        rejected.append(log)
        blocked.update(ids)
        if len(blocked)==len(pool) or len(rejected)>=3:
            return specs,dict(log,attempts=rejected)


def line_load(result):
    jumps=result['shading']['jumps']
    return dict(jumps=len(jumps),weighted_turn=sum(x['mean_deg']*x['span'] for x in jumps),
                interruptions=len(result['shading']['interruptions']),
                cuts=len(result['cuts']['runs']),folds=len(result['folds']),geometry=len(result['risks']))


def preflight(mesh,specs,geo,records,cfg,factor,key,pool,ids,nviews,baseline):
    changes=[pool[i] for i in ids]
    chosen=profile_repair.apply(specs,changes)
    log=dict(training_views=nviews,training_seed=key,trials=len(pool),
             selected=[v for _,v in changes],requires_recheck=True)
    if changes and cfg.get('corner_normals_sha256') and cfg.get('relief_windows'):
        # Rebuild the whole batch. Individual gains do not compose on overlapping skins.
        from fixed_light import review
        from hybridfit.codec import checked
        updated=geo.copy()
        rec=records.copy()
        for _,v in changes:
            k=v['part']
            surf=checked(chosen[k])
            updated[k]=sample(chosen[k],factor)
            rec[k]=dict(records[k],grid=[surf.width,surf.height])
        fields,issues=review(mesh,[(geo,records),(updated,rec)],cfg['relief_windows'])
        log['fixed_light']=fields
        veto={k:[msg for msg in reasons if msg.startswith('regression') or msg=='no smooth coverage']
              for k,reasons in issues.items()}
        veto={k:v for k,v in veto.items() if v}
        import feature_returns
        returns,turn_flags=feature_returns.review(mesh,[tr.util.concatenate(list(g.values()))
                                                for g in (geo,updated)],cfg['relief_windows'])
        log['returns']={k:[{a:b for a,b in t.items() if a!='rows'} for t in v['results']]
                        for k,v in returns.items()}
        for k,reasons in turn_flags.items():
            for msg in reasons:
                if msg.startswith('regression'):veto.setdefault(k,[]).append('turn '+msg)
        if not veto:
            from flowlines import screen
            now=screen(mesh,tr.util.concatenate(list(updated.values())),updated,rec)
            old_scores,new_scores=map(line_load,(baseline,now))
            log['moving_light']=[old_scores,new_scores]
            worse=[k for k in new_scores if new_scores[k]>old_scores[k]]
            if worse:veto['moving_probes']=worse
        if veto:
            log.update(reason='Replan the supporting surface and its neighbours',
                       veto=veto,rejected=log['selected'],selected=[])
            return specs,log
    return chosen,log


def trial(root,folder,dest,pixels):
    """Run after a complete diagnostic draft, even when assembly is blocked."""
    import secrets
    from paired_views import snapshot
    from visual import emit
    from parts import digest
    from hybridfit.codec import load,dump,Spec
    from surface_checkpoint import resume
    cfg=load(root/'main/protocol.json')
    meta=load(folder/'skins.json')
    if (folder/'author.json').exists() and load(folder/'author.json')['obj']!=cfg['obj_hash']:
        raise ValueError('Different source')
    if (folder/'all.glb').exists() and digest(folder/'all.glb')!=meta.get('glb_sha256'):
        raise ValueError('Stale preview')
    paths=[root/'input/mesh.npz',root/'main/protocol.json',folder/'skins.blocks.xml',folder/'skins.json']
    before=[digest(p) for p in paths]
    geo,records=snapshot(folder)
    specs={k:Spec(**r['spec']) for k,r in records.items()}
    factor=meta['game_units_per_source']
    if pixels<100 or not np.isfinite(factor) or factor<=0:raise ValueError('Scale or pixel count')
    permitted(specs,records,cfg)
    dest.mkdir(parents=True,exist_ok=False)
    new,log=propose(root,specs,geo,records,cfg,factor,secrets.token_hex(12))
    log.update(diagnostic_only=True,inputs=before)
    dump(dest/'proposal.json',log)
    if not log.get('selected'):return None
    if before!=[digest(p) for p in paths]:raise ValueError('Inputs changed during search')
    output=dest/'decoded'
    emit(output,{k:(s,records[k]['kind']) for k,s in new.items()},factor,meta.get('layers'))
    return resume(root,output,dest/'review',folder,pixels)
