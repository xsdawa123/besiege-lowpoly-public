# Besiege LowPoly | Copyright (c) 2026 xsd
"""Orthogonal checks on decoded geometry. A checkpoint cannot authorize export."""
from collections import Counter
from pathlib import Path
import numpy as np
import trimesh as tr
from hybridfit.codec import dump, load
from parts import digest


def collect(tasks, dest):
    """Failure of one measurement must never mark another as passed or skip it."""
    summary={}
    for key,task in tasks.items():
        try:
            obj,issues=task()
            dump(dest/(key+'.json'),obj)
            summary[key]=dict(status='review' if issues else 'clear',issues=issues)
        except (KeyError,IndexError,ValueError,RuntimeError,ArithmeticError,AssertionError,OSError) as error:
            summary[key]=dict(status='error',reason=f'{type(error).__name__}: {error}')
    return summary


def run(root,geo,records,factor,dest,cfg,*,baseline=None,pixels=256):
    from optics import raw_mesh
    import flowlines, curve_review, visual, contour_guard
    from paired_views import snapshot
    from quality_cycle import inspect_design
    dest.mkdir(parents=True,exist_ok=False)
    source=raw_mesh(root)
    mesh=tr.util.concatenate(list(geo.values()))
    def joints():
        _,groups,errors=inspect_design(records,cfg)
        rows=[dict(a=s['a'],b=s['b'],**visual.seam(records,factor,s)) for s in cfg.get('seams',[])]
        errors+=['unplanned '+str(x) for x in curve_review.unplanned(records,cfg)]
        return dict(rows=rows,groups=groups,design=errors),dict(
            failed=sum(x['failed'] for x in rows),design=len(errors)) if errors or any(x['failed'] for x in rows) else {}
    observed={}
    def screen():
        result=flowlines.screen(source,mesh,geo,records)
        light=result['shading']
        observed['candidate']=light['jumps']
        issues=dict(geometry=len(result['risks']),folds=len(result['folds']),cuts=len(result['cuts']['runs']),
                    jumps=len(light['jumps']),interruptions=len(light['interruptions']))
        if len(geo)>1 and not light['paired']:issues['no_pairs']=1
        result['by_piece']={k:dict(Counter(r['part'] for r in rows)) for k,rows in
            [('jumps',light['jumps']),('geometry',result['risks']),('cuts',result['cuts']['runs'])]}
        return result,{k:v for k,v in issues.items() if v}
    def lights():
        result=curve_review.run(root,source,curve_review.split_display(geo,records),cfg)
        return result,result['review']
    def contours(final=False):
        prior,_=snapshot(baseline)
        before=load(baseline/'skins.json')
        if before['game_units_per_source']!=factor:raise ValueError('Incompatible scale')
        moving=contour_guard.changed(prior,geo)
        if not moving:raise ValueError('No geometry changed')
        def group(data,names):return tr.util.concatenate([data[k] for k in sorted(names)])
        fixed=set(prior)-moving
        key=digest(root/'input/mesh.npz')+('/postflight' if final else '/surface-review')
        size=max(512,pixels) if final else pixels
        owners=[np.repeat(sorted(moving),[len(x[k].faces) for k in sorted(moving)]) for x in (prior,geo)]
        result=contour_guard.inspect(source,[group(x,moving) for x in (prior,geo)],size,key,8 if final else 6,owners=owners,
            static=group(prior,fixed) if fixed else None,fan=2 if final else 1)
        result.update(seed=key,pixels=size,baseline=digest(baseline/'skins.blocks.xml'))
        return result,[i for i,v in enumerate(result['views']) if v['change']<0]
    tasks={'joints':joints,'flowlines':screen}
    if cfg.get('light_windows'):tasks['light-lines']=lights
    if cfg.get('light_windows'):
        def ownership():
            import light_ownership
            original=source
            if cfg.get('corner_normals_sha256'):
                path=root/'input/corner_normals.npy'
                if digest(path)!=cfg['corner_normals_sha256']:raise ValueError('Changed corner normals')
                original=curve_review.corner_mesh(source,np.load(path,allow_pickle=False))
            data=light_ownership.inspect(original,geo,records,cfg['light_windows'])
            return data,[k for k,row in data.items() if row['angle_p95'] is None]
        tasks['light-owners']=ownership
    if baseline is not None:
        def edges():
            from shared_edges import contract
            result=contract(load(baseline/'skins.json')['records'],records)
            return result,len(result['lost'])
        tasks.update(contour=contours,postflight=lambda:contours(True),incidence=edges)
        if cfg.get('corner_normals_sha256'):
            def stripes():
                from normal_trials import stripe_replay
                path=root/'input/corner_normals.npy'
                if digest(path)!=cfg['corner_normals_sha256']:raise ValueError('Changed corner normals')
                prior,recs=snapshot(baseline)
                old=flowlines.screen(source,tr.util.concatenate(list(prior.values())),prior,recs)
                reference=curve_review.corner_mesh(source,np.load(path,allow_pickle=False))
                result=stripe_replay(reference,prior,recs,geo,records,old['shading']['jumps'])
                return result,{k:len(result[k]) for k in ('regressed','unverified') if result[k]}
            tasks['stripes']=stripes
            def new_stripes():
                from normal_trials import stripe_replay
                path=root/'input/corner_normals.npy'
                if digest(path)!=cfg['corner_normals_sha256']:raise ValueError('Changed corner normals')
                prior,recs=snapshot(baseline)
                reference=curve_review.corner_mesh(source,np.load(path,allow_pickle=False))
                # New probes, unchanged temporal order. Disappearing and
                # newly exposed stripes are evaluated independently.
                result=stripe_replay(reference,prior,recs,geo,records,observed['candidate'])
                return result,{k:len(result[k]) for k in ('regressed','unverified') if result[k]}
            tasks['candidate-stripes']=new_stripes
    if cfg.get('detail_checks'):
        def isolated():
            import part_relief
            old=snapshot(baseline)[0] if baseline else None
            data=part_relief.survey(root,source,geo,cfg,old)
            return data,sorted(part_relief.issues(data))
        tasks['part-relief']=isolated
        if cfg.get('corner_normals_sha256'):
            import feature_neighbours
            tasks['neighbours']=lambda:feature_neighbours.checkpoint(root,cfg,geo,records,baseline)
    if cfg.get('relief_windows'):
        def relief():
            from relief_sections import review
            return review(source,mesh,cfg['relief_windows'],snapshot(baseline)[0] if baseline else None)
        tasks['relief']=relief
        def returns():
            import feature_returns
            batch=[mesh]
            if baseline is not None:
                batch.insert(0,tr.util.concatenate(list(snapshot(baseline)[0].values())))
            return feature_returns.review(source,batch,cfg['relief_windows'])
        tasks['returns']=returns
        def troughs():
            import repartition
            batch=[mesh]
            if baseline is not None:
                batch.insert(0,tr.util.concatenate(list(snapshot(baseline)[0].values())))
            return repartition.review(source,batch,cfg['relief_windows'])
        tasks['troughs']=troughs
        if cfg.get('corner_normals_sha256'):
            from fixed_light import checkpoint
            tasks['fixed-light']=lambda:checkpoint(root,cfg,geo,records,baseline)
    if cfg.get('junction_windows'):
        def junctions():
            import junction_depth
            batch=[mesh]
            if baseline is not None:
                batch.insert(0,tr.util.concatenate(list(snapshot(baseline)[0].values())))
            return junction_depth.inspect(source,batch,cfg['junction_windows'])
        tasks['junction-depth']=junctions
    checks=collect(tasks,dest)
    report=dict(diagnostic_only=True,source=digest(root/'input/mesh.npz'),count=len(geo),
                checks=checks,missing=[k for k in ('light-lines','contour') if k not in tasks],
                needs_review=any(k not in tasks for k in ('light-lines','contour')) or any(v['status']!='clear' for v in checks.values()))
    dump(dest/'summary.json',report)
    return report


def resume(root,folder,dest,baseline=None,pixels=256):
    from paired_views import snapshot
    config=load(root/'main/protocol.json')
    data=load(folder/'skins.json')
    if pixels<100 or not np.isfinite(data['game_units_per_source']) or data['game_units_per_source']<=0:
        raise ValueError('Invalid scale or review resolution')
    for path in (folder,baseline):
        if path is None:continue
        meta=load(path/'skins.json')
        if (path/'all.glb').exists() and digest(path/'all.glb')!=meta.get('glb_sha256'):
            raise ValueError('Preview checksum mismatch')
        if (path/'author.json').exists() and load(path/'author.json')['obj']!=config['obj_hash']:
            raise ValueError('Source mismatch')
        if data.get('layers')!=meta.get('layers'):raise ValueError('Changed group assignments')
    watched=[root/'input/mesh.npz',root/'main/protocol.json']
    watched.extend(path/n for path in (folder,baseline) if path is not None for n in ('skins.json','skins.blocks.xml'))
    sig=[digest(path) for path in watched]
    geo,records=snapshot(folder)
    report=run(root,geo,records,data['game_units_per_source'],dest,config,baseline=baseline,pixels=pixels)
    if sig!=[digest(path) for path in watched]:
        report.update(needs_review=True,error='Source, candidate or baseline changed during review')
        dump(dest/'summary.json',report)
        raise ValueError(report['error'])
    report.update(protocol=digest(root/'main/protocol.json'),xml=digest(folder/'skins.blocks.xml'),controls=digest(folder/'skins.json'))
    dump(dest/'summary.json',report)
    return report
