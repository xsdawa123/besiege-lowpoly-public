# Besiege LowPoly | Copyright (c) 2026 xsd
"""V5. A trusted authoring step, then an independent read-only inspector."""
from pathlib import Path
import importlib.util
import json
import numpy as np
import trimesh as tr
from hybridfit.codec import load, dump, entry, checked, Spec, write_records
from residual import readback
from parts import digest, partition
from flow import component_graph
from assembly_rays import probes
from junctions import sweeps
from flowlines import screen, replay
import seam_profiles
from autoview import frame, select, unit
from optics import project
from hybridfit.ray import cast, engine
from scipy.spatial import cKDTree



def layers_for(keys, cfg):
    override = cfg.get('layer_overrides', {})
    if set(override)-set(keys):
        raise ValueError('Stale layer overrides')
    layers = {k: override.get(k, cfg['layers'][k.split('_')[0]]) for k in keys}
    if not all(isinstance(v, str) and v.strip() for v in layers.values()):
        raise ValueError('Missing layer')
    return layers


def emit(folder, units, factor=2.5, layers=None):
    """Write the measured units exactly as supplied. No fitting or automatic repair."""
    folder = Path(folder)
    if not units or not np.isfinite(factor) or factor <= 0:
        raise ValueError('Empty model or invalid model scale')
    records = {k: entry(sp, kind, [k]) for k, (sp, kind) in units.items()}
    folder.mkdir(parents=True, exist_ok=False)
    drift = write_records(folder, records, factor)
    g = dict(zip(*readback(folder)[::-1], strict=True))
    scene = tr.Scene()
    parents = {}
    if layers:
        for group in sorted(set(layers.values())):
            parents[group] = 'layer.' + group
            scene.graph.update(frame_to=parents[group], frame_from=scene.graph.base_frame, matrix=np.eye(4))
    for k, m in g.items():
        parent = parents[layers[k]] if layers else scene.graph.base_frame
        scene.add_geometry(m, node_name=k, geom_name=k, parent_node_name=parent)
    scene.export(folder / 'all.glb')
    data = load(folder / 'skins.json')
    data.update(layers=layers, glb_sha256=digest(folder / 'all.glb'), drift=drift)
    dump(folder / 'skins.json', data)
    return g


def draft(root, src, out, budget=150, *, local_only=False, part=None):
    # Only explicitly requested, trusted scripts outside the input archive.
    cfg = load(src / 'layout.json')
    if cfg['obj_hash'] != load(root / 'input/input.json')['hash']:
        raise ValueError('Different OBJ. Remeasure the source.')
    import structure
    ledger = structure.verify(root, budget, cfg=cfg)
    units, files = {}, {}
    for name in cfg['modules']:
        if not name.isidentifier():
            raise ValueError(name)
        path = src / (name + '.py')
        files[name] = digest(path)
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        group = mod.build()
        if units.keys() & group.keys():
            raise ValueError('Duplicate skin name')
        units.update(group)
    import local_review
    if local_review.active(root):
        if out.exists():raise FileExistsError(out)
        if not local_only:structure.assign(ledger,units)
        local_review.validate(root,ledger)
        records={key:entry(sp,kind,[key]) for key,(sp,kind) in units.items()}
        target=out if local_only else out.with_name(out.name+'.local')
        if target.exists():raise FileExistsError(target)
        local_review.stage(root,ledger,records,cfg['factor'],target,part)
        if local_only:
            print('Local geometry only:',target/'local-review.json')
            return
    elif local_only:
        raise ValueError('Local checks require a fresh project')
    structure.assign(ledger, units)
    from feature_contract import protocol
    main = load(protocol(root,'main'))
    if 'light_windows' in main:
        from curve_review import unplanned
        from dataclasses import asdict
        if main['light_windows'] != load(protocol(root,'fine')).get('light_windows'):
            raise ValueError('Use the same light windows in both partitions')
        omitted = unplanned({k:dict(spec=asdict(sp)) for k,(sp,_) in units.items()},main)
        if omitted:
            raise ValueError('Classify all shared solver edges before freezing: '+str(omitted))
    structure.verify(root, budget, cfg=cfg)
    g = emit(out, units, cfg['factor'], layers_for(units, cfg) if 'layers' in cfg else None)
    structure.replay(root, ledger, g, out)
    dump(out/'author.json', dict(obj=cfg['obj_hash'], modules=files))
    print(out, len(g), flush=True)


def inventory(root, path):
    info = load(root/'inventory/inventory.json')
    if info['source'] != digest(root/'input/mesh.npz') or info['mapping'] != digest(root/'inventory/faces.npz'):
        raise ValueError('Inventory no longer matches input mesh')
    cfg = load(path)
    cfg.setdefault('workflow',info.get('workflow',5))
    if cfg['obj_hash'] != load(root/'input/input.json')['hash']:
        raise ValueError('Protocol belongs to a different source')
    rows, ids = partition(root/'inventory', path.with_name('plan.json'))
    if any(not r.get('note') or r.get('status') not in ('kept','simplified','hidden','omitted') for r in rows):
        raise ValueError('Record evidence for every partition')
    if not cfg.get('regions') or not any(r['primary'] for r in cfg['regions']):
        raise ValueError('No primary region')
    names = [r['name'] for r in cfg['regions']]
    if len(set(names)) != len(names) or 'all' in names:
        raise ValueError('Ambiguous region')
    expected = {r['name'] for r in rows if r['status'] in ('kept','simplified')}
    assigned = [part for r in cfg['regions'] for part in r['sources']]
    if set(assigned) != expected or len(set(assigned)) != len(assigned):
        raise ValueError('Unmeasured source region')
    return cfg, rows, ids


def selector(names, prefixes):
    return [k for k in names if k.split('_')[0] in prefixes]


def visible(src, dst, key, pixels, pairs, baseline=None):
    """Frozen source cameras; report missing silhouette, overshoot and worst local depth."""
    axes, warnings = frame(src.triangles)
    directions = select(src.triangles, axes, key, count=pairs)
    models = [src,dst] if baseline is None else [src,dst,baseline]
    trees = [engine(m) for m in models]
    clouds = [[], []]
    views = []
    # Directions are source-only. Frame both objects together to capture overshoot.
    bounds = np.array([np.min([m.bounds[0] for m in models],0), np.max([m.bounds[1] for m in models],0)])
    span = np.linalg.norm(np.ptp(bounds, axis=0))
    for n in directions:
        for eye in (n, -n):
            o, d, shape = project(bounds, eye, pixels, 2*span)
            hits = [cast(t, o, d) for t in trees]
            a, b = [np.isfinite(p[:,0]) for p in hits[:2]]
            for bucket, p, h in zip(clouds, hits, (a,b)):
                bucket.append(p[h])
            both = a & b
            if not (a|b).any():
                raise ValueError('Empty projection, increase pixel density')
            error = np.linalg.norm(hits[0]-hits[1], axis=1)
            worst = int(np.nanargmax(error)) if both.any() else int(np.argmax(a))
            views.append(dict(eye=eye, iou=float(both.sum()/(a|b).sum()),
                              missing=int((a&~b).sum()), extra=int((~a&b).sum()),
                              worst=hits[0][worst] if a[worst] else hits[1][worst],
                              max_depth=float(error[worst]) if both.any() else None))
            if baseline is not None:
                from contour_guard import measure, difference
                old = measure(a, np.isfinite(hits[2][:,0]))
                current = measure(a,b)
                views[-1].update(before=old, after=current, change=difference(old,current))
    raw, new = [np.vstack(q) for q in clouds]
    if not len(raw) or not len(new):
        raise ValueError('Empty point cloud')
    errors = [cKDTree(a).query(b, workers=2)[0] for a,b in [(raw,new),(new,raw)]]
    return dict(iou=float(np.mean([v['iou'] for v in views])),
                mean=float(np.mean([x.mean() for x in errors])),
                p95=float(np.mean([np.quantile(x,.95) for x in errors])),
                bounds=bounds, warnings=warnings, views=views)


def sample_section(mesh, axis, station, cross):
    # Intersect true triangles at a station; include points at seams only once.
    u = unit(axis)
    v = unit(cross)
    if abs(u@v) > 1.e-5:
        raise ValueError('Section axis must be perpendicular to the measurement')
    lines = tr.intersections.mesh_plane(mesh, u, u*station)
    if not len(lines):
        return None
    d = lines.reshape(-1,3)@v
    return np.array([d.min(), d.max()])


def profile(src, dst, c):
    if not np.isfinite(c['tolerance']) or c['tolerance'] <= 0 or not c['stations']:
        raise ValueError('Empty section specification')
    data = []
    for z in c['stations']:
        a,b = [sample_section(m,c['axis'],z,c['cross']) for m in [src,dst]]
        if a is None:
            raise ValueError('Section misses source: '+str(z))
        data.append(dict(station=z, source=a, actual=b, failed=b is None or bool(abs(b-a).max()>c['tolerance'])))
    return data


def seam(records, factor, config):
    from seams import boundary, interpolate
    samples = np.linspace(0,1,41)
    if config['tolerance'] <= 0 or not np.isfinite(config['tolerance']):
        raise ValueError('Invalid seam tolerance')
    def side(spec):
        name, index, sign = spec
        if sign not in (-1,1) or index not in range(4):
            raise ValueError('Unknown outer face or boundary')
        s = checked(Spec(**records[name]['spec']))
        if not s.quad:
            raise ValueError('Register triangular junctions as profiles')
        p,n = s.grid()
        xyz = s.machine(p + sign*s.h*n)/factor
        # Area-weighted exterior vertex normals of the tessellated face.
        a,b,c,d = xyz[:-1,:-1],xyz[1:,:-1],xyz[:-1,1:],xyz[1:,1:]
        f = np.cross(b-a,c-a)
        g = np.cross(b-c,d-c)
        normal = np.zeros_like(xyz)
        normal[:-1,:-1] += f
        normal[1:,1:] += g
        normal[1:,:-1] += f+g
        normal[:-1,1:] += f+g
        edge = boundary(xyz,index)
        norm = boundary(normal,index)*sign
        norm = norm/np.linalg.norm(norm,axis=1)[:,None]
        distance = np.r_[0,np.linalg.norm(np.diff(edge,axis=0),axis=1).cumsum()]
        if not np.isfinite(norm).all() or distance[-1] <= 0:
            raise ValueError('Degenerate border')
        return len(edge)-1, interpolate(edge,samples), np.stack([np.interp(samples,distance/distance[-1],x) for x in norm.T],1)
    sa,a,x = side(config['a'])
    sb,b,y = side(config['b'])
    if np.linalg.norm(a-b[::-1]) < np.linalg.norm(a-b):
        b,y = b[::-1],y[::-1]
    dot = np.sum(x*y,axis=1)/np.linalg.norm(x,axis=1)/np.linalg.norm(y,axis=1)
    angle = float(np.rad2deg(np.arccos(np.clip(dot,-1,1))).max())
    distance = float(np.linalg.norm(a-b,axis=1).max())
    return dict(angle=angle, distance=distance, subdivisions=[sa,sb],
                failed=sa!=sb or angle>1.5 or distance>config['tolerance'])


def audit(root, folder, protocol, out, budget=150, pixels=240, key='review', reference=None, baseline=None, save=None):
    cfg, rows, ids = inventory(root, protocol)
    paths = [folder/f for f in ('skins.json','skins.blocks.xml','all.glb')] + [protocol,protocol.with_name('plan.json')]
    if cfg.get('workflow',5) not in (5,6):
        raise ValueError('Unsupported protocol version')
    if save and baseline:
        raise ValueError('compare a save against its approved preview separately')
    if save:
        paths.append(save)
    if baseline:
        paths.extend(baseline/k for k in ('skins.json','skins.blocks.xml','all.glb'))
    paths.extend([root/'inventory/faces.npz', root/'inventory/inventory.json', root/'input/input.json'])
    frozen = [digest(f) for f in paths]
    data = load(paths[0])
    if frozen[2] != data['glb_sha256']:
        raise ValueError('Stale preview')
    if (folder/'author.json').exists() and load(folder/'author.json')['obj'] != cfg['obj_hash']:
        raise ValueError('Wrong candidate source')
    if pixels < 100:
        raise ValueError('Insufficient resolution')
    geo = dict(zip(*readback(folder)[::-1], strict=True))
    layers = layers_for(geo, cfg)
    if data.get('layers') is not None and data['layers'] != layers:
        raise ValueError('Layer assignments have changed')
    preview = tr.load_scene(paths[2], process=False)
    if set(preview.graph.nodes_geometry) != set(geo):
        raise ValueError('Preview object list changed')
    for k,m in geo.items():
        mat, obj_name = preview.graph[k]
        mesh = preview.geometry[obj_name]
        if (not np.allclose(mat,np.eye(4)) or not np.array_equal(mesh.faces,m.faces)
                or not np.array_equal(mesh.vertices.astype('f'),m.vertices.astype('f'))):
            raise ValueError('Preview and readback disagree: '+k)
        if data.get('layers') and preview.graph.transforms.parents[k] != 'layer.' + layers[k]:
            raise ValueError('Preview hierarchy disagrees: '+k)
    prior_geo = None
    saved = None
    if save:
        from save_review import read_save
        prior_geo = geo
        geo,data,saved = read_save(folder,data,save,cfg)
    if baseline:
        meta = load(baseline/'skins.json')
        if meta['glb_sha256'] != digest(baseline/'all.glb'):
            raise ValueError('Stale baseline')
        if (baseline/'author.json').exists() and load(baseline/'author.json')['obj'] != cfg['obj_hash']:
            raise ValueError('Baseline belongs to another source')
        prior_geo = dict(zip(*readback(baseline)[::-1], strict=True))
        if meta.get('layers') and layers_for(prior_geo,cfg) != meta['layers']:
            raise ValueError('Baseline layers differ from protocol')
    src = np.load(root/'input/mesh.npz')
    obj = tr.Trimesh(src['v'],src['f'],process=False)
    dst = tr.util.concatenate(list(geo.values()))
    report = dict(input_hashes=frozen[:5], additional_hashes=frozen[5:], count=len(geo), seed=key, pixels=pixels,
                  regions={}, coverage=dict(faces=len(ids), groups=len(src['offsets'])-1, partitions=len(rows)))
    flags = report['flags'] = []
    if load(root/'inventory/inventory.json').get('workflow',5)>=6:
        import structure
        ledger = structure.verify(root, budget)
        structure.assign(ledger, geo)
        from feature_contract import missing
        flags.extend('missing check '+k for k in missing(cfg))
        if cfg.get('workflow')!=6:
            raise ValueError('Do not downgrade source workflow')
        proof = folder/'landmarks.json'
        if (not proof.exists() or load(proof)['lock']!=digest(root/'structure.lock.json')
                or load(proof)['preview']!=frozen[2]):
            flags.append('stale or missing structural replay')
    report.update(source=cfg['obj_hash'], geometry_hash=digest(root/'input/mesh.npz'),
                  limits=dict(overall=.97, primary=.95, distance=np.max(obj.extents)*.003,
                              normal_degrees=1.5, budget=budget))
    report['min_scale'] = min(min(row['spec']['scale']) for row in data['records'].values())
    report['min_grid'] = min(min(row['grid']) for row in data['records'].values())
    report['max_grid'] = max(max(row['grid']) for row in data['records'].values())
    report['unchecked'] = [label for label in ('seams','probes','join','clear','sweeps','continuous_strips','feature_strips','support_band','wall_regions','interior_paths') if not cfg.get(label)]
    report['workflow'] = cfg.get('workflow',5)
    report['comparison'] = 'save_vs_preview' if save else 'revision' if baseline else 'source'
    report['direction_losses'] = []
    if saved is not None:
        report['save'] = saved
        flags.extend(saved['issues'])
    if len(geo)>budget:
        flags.append('budget')
    if not np.isfinite(dst.vertices).all():
        raise ValueError('Invalid coordinates')
    graph = component_graph(geo)
    report['contacts'] = graph
    free = {frozenset(x) for x in cfg.get('independent',[])}
    detached = {frozenset(x) for x in graph['components'][1:]}
    if detached != free:
        flags.append('unregistered component or missing separation')
    edges = {frozenset(x) for x in graph['links']}
    for mode in ('join','clear'):
        for a,b in cfg.get(mode,[]):
            if a not in geo or b not in geo or (frozenset([a,b]) in edges) != (mode=='join'):
                flags.append(mode+' '+a+' '+b)
    out.mkdir(exist_ok=False)
    if 'light_windows' in cfg:
        from curve_review import run as curve_review, split_display
        welded = curve_review(root,obj,dst,cfg)
        dump(out/'light-welded.json',welded)
        transitions = curve_review(root,obj,split_display(geo,data['records']),cfg)
        transitions['candidate'] = 'separate sheet and wall normals, mesh proxy'
        report['normal_sensitivity'] = sorted(set(welded['review']) ^ set(transitions['review']))
        if report['normal_sensitivity']:
            flags.append('review lighting sensitivity to wall normals')
        dump(out/'light-lines.json',transitions)
        report['light_review'] = transitions['review']
        flags.extend('light transition '+name for name in transitions['review'])
    if load(root/'inventory/inventory.json').get('workflow',5)>=6:
        import local_review
        if local_review.active(root):
            local = local_review.run(root,ledger,geo,assembly=True)
            dump(out/'local-review.json',local)
            report['local_failures'] = local['failed']
            flags.extend('local feature '+name for name in local['failed'])
        report['landmarks'] = structure.replay(root, ledger, geo, out, folder/'all.glb')
        flags.extend(load(out/'landmarks.json')['issues'])
        if baseline:
            prior = load(baseline/'landmarks.json')
            if prior['lock']!=digest(root/'structure.lock.json') or prior['preview']!=digest(baseline/'all.glb'):
                raise ValueError('Stale baseline feature measurements')
            for old,new in zip(prior['parts'],report['landmarks'],strict=True):
                for a,b in zip(old['features'],new['features'],strict=True):
                    if a['name']!=b['name'] or (not a['failed'] and b['failed']):
                        flags.append('lost feature '+new['name']+' / '+b['name'])
    if saved is not None:
        scene = tr.Scene()
        for key_name,mesh in geo.items():
            scene.add_geometry(mesh,node_name=key_name,geom_name=key_name)
        scene.export(out/'readback.glb')
        saved['readback'] = digest(out/'readback.glb')
    index = {r['name']:i for i,r in enumerate(rows)}
    units = {}
    cache = root/'audit-cache'
    cache.mkdir(exist_ok=True)
    measured_prior = set()
    def measure(name, a, b, primary, parts, detail):
        old = None
        if prior_geo is not None:
            from paired_views import region_keys
            keys = region_keys(prior_geo,detail)
            if detail:
                if measured_prior.intersection(keys):
                    raise ValueError('Duplicate baseline ownership')
                measured_prior.update(keys)
            old = tr.util.concatenate([m for k,m in prior_geo.items() if k in keys])
        import hashlib
        token = hashlib.sha256()
        for x in (digest(Path(__file__)),digest(Path(__file__).with_name('optics.py')),
                  digest(Path(__file__).with_name('autoview.py')),key,name,str(pixels)):
            token.update(x.encode()+b'\0')
        for mesh in ([a,b] if old is None else [a,b,old]):
            token.update(mesh.vertices.tobytes())
            token.update(mesh.faces.tobytes())
        slot = cache/(token.hexdigest()+'.json')
        if slot.exists():
            result = load(slot)
        else:
            result = visible(a,b,key+name,pixels,6 if name=='all' else 3,old)
            dump(slot,result)
        report['regions'][name] = r = dict(result, primary=primary, skins=parts)
        for index_view, view in enumerate(result['views']):
            if view.get('change',0) < 0:
                report['direction_losses'].append(dict(region=name,index=index_view,eye=view['eye'],change=view['change']))
                flags.append(f'{name} direction {index_view} regressed')
        if primary and result['iou'] < (.97 if name=='all' else .95):
            flags.append(name+' silhouette')
        if name=='all' and result['mean'] > np.max(obj.extents)*.003:
            flags.append('surface distance')
        r['sections'] = [profile(a,b,c) for c in detail.get('sections',[])]
        if any(t['failed'] for values in r['sections'] for t in values):
            flags.append(name+' section')
        dump(out/'audit.json',report)
        print(name, round(r['iou'],5), round(r['mean'],5), flush=True)
    measure('all',obj,dst,True,list(geo),{})
    for detail in cfg['regions']:
        name = detail['name']
        default = selector(geo,detail['prefixes'])
        include = set(detail.get('include',[]))
        exclude = set(detail.get('exclude',[]))
        if include-set(geo) or exclude-set(default) or include & exclude:
            raise ValueError('Stale object assignment: '+name)
        owned = (set(default)-exclude) | include
        sub = [k for k in geo if k in owned]
        if not sub or units.keys() & set(sub):
            raise ValueError('Missing or overlapping ownership: '+name)
        for k in sub:
            units[k] = dict(region=name,layer=layers[k])
        mask = np.isin(ids,[index[n] for n in detail['sources']])
        part = tr.Trimesh(src['v'],src['f'][mask],process=False)
        part.remove_unreferenced_vertices()
        measure(name,part,tr.util.concatenate([geo[k] for k in sub]),detail['primary'],sub,detail)
    if set(geo) != set(units):
        raise ValueError('Unmapped skins '+str(set(geo)-set(units)))
    if prior_geo is not None and set(prior_geo) != measured_prior:
        raise ValueError('Unassigned baseline skins')
    report['ownership'] = units
    from detail_review import check, local_checks
    with np.load(root/'inventory/faces.npz') as mapping:
        if save and any('baseline_nodes' in item for item in cfg.get('detail_checks',[])):
            # Old revision labels are irrelevant when verifying the approved preview.
            cfg = dict(cfg, detail_checks=[{k:v for k,v in item.items() if k != 'baseline_nodes'}
                                          for item in cfg['detail_checks']])
        details = check(obj,geo,mapping,cfg,key,prior_geo)
    dump(out/'details.json',details)
    report['details'] = dict(status=details['status'],sha256=digest(out/'details.json'),
                             issues=len(details['issues']))
    if details['status']=='not_registered':
        report['unchecked'].append('detail_checks')
    flags.extend(details['issues'])
    interfaces = local_checks(root,obj,geo,cfg,key)
    report['interfaces'] = interfaces
    flags.extend(interfaces['issues'])
    if cfg.get('workflow') == 6:
        from detail_review import coverage
        flags.extend(coverage(cfg,units))
    dump(out/'audit.json',report)
    for ray in cfg.get('probes',[]):
        if not all(np.isfinite(ray[k]) and ray[k]>0 for k in ('radius','tolerance')):
            raise ValueError('Invalid probe '+ray['name'])
    report['probes'] = probes(obj,dst,cfg.get('probes',[]))
    report['seams'] = [dict(c, **seam(data['records'],data['game_units_per_source'],c)) for c in cfg.get('seams',[])]
    for row in report['seams']:
        row['contact'] = frozenset((row['a'][0],row['b'][0])) in edges
        if not row['contact'] and row['distance'] > 1e-6:
            row['failed'] = True
    report['sweeps'] = sweeps(obj,dst,cfg.get('sweeps',[]))
    from feature_scan import scan as feature_scan
    parts_per_face = np.repeat(np.arange(len(geo)), [len(m.faces) for m in geo.values()])
    ownership = (ids,[r['name'] for r in rows],parts_per_face,list(geo))
    local = feature_scan(obj,dst,pixels,key,ownership,cfg.get('occlusion',[]))
    if local['interior_cuts']:
        flags.append('source-interior depth cuts need review')
    if local['occluded_samples']:
        flags.append('unexpected first-hit part')
    local.update(source=report['geometry_hash'], model=saved['sha256'] if save else frozen[2])
    dump(out/'features.json', local)
    report['features'] = dict(status=local['status'], flagged_tiles=local['flagged_tiles'],
                              interior_cuts=local['interior_cuts'],
                              occluded=local['occluded_samples'], views=len(local['views']), sha256=digest(out/'features.json'))
    if local['status'] == 'review':
        flags.append('local depth or relief needs review')
    scan = screen(obj,dst,geo,data['records'])
    scan['input_hashes'] = frozen[:5]
    scan['additional_hashes'] = frozen[5:]
    scan['geometry_hash'] = report['geometry_hash']
    if reference is not None:
        prior=load(reference)
        if prior.get('geometry_hash')!=scan['geometry_hash']:
            raise ValueError('Prior scan used different source geometry')
        scan['reference']=digest(reference)
        scan['replay']=replay(prior,dst)
        scan['cut_replay']=seam_profiles.replay_profiles(prior,dst)
        if scan['cut_replay']['status'] in ('review','unverified'):
            flags.append('previous cut profiles need review')
        if any(v['status']!='below_trigger' for v in scan['replay']):
            flags.append('previous locations need review')
    dump(out/'flowlines.json',scan)
    report['flowlines'] = dict(tested=scan['tested'], visible=scan['visible'],
                               comparable=scan['comparable'], risks=len(scan['risks']),folds=list(scan['folds']),
                               unseen=[k for k,v in scan['coverage'].items() if not v['comparable']])
    report['flowlines']['cuts']=seam_profiles.summary(scan['cuts'])
    if scan['cuts']['runs']:
        flags.append('bounded depth cuts need review')
    light=scan['shading']
    report['flowlines']['shading']={k:(len(v) if isinstance(v,list) else v) for k,v in light.items()}
    if light['jumps'] or light['interruptions'] or (len(geo)>1 and not light['paired']):
        flags.append('visible skin boundaries need review')
    if scan['risks'] or scan['folds'] or (len(geo)>1 and not scan['comparable']):
        flags.append('surface transitions need review')
    for field in ('probes','seams','sweeps'):
        for i,v in enumerate(report[field]):
            if v['failed']:
                flags.append(field+' '+str(i))
    if report['workflow'] == 6:
        from surface_priority import inspect, queue
        surface = inspect(obj,geo,prior_geo,(ids,[r['name'] for r in rows]),key)
        surface.update(source=report['geometry_hash'], model=local['model'], seed=key, frozen=frozen)
        actions = queue(surface,scan,report)
        state = surface['summary']['status']
        if state != 'no_trigger':
            flags.append('surface_priority '+state)
        dump(out/'surface.json',surface)
        dump(out/'repair_order.json',actions)
        report['surface'] = dict(surface['summary'],sha256=digest(out/'surface.json'),
                                 order_sha256=digest(out/'repair_order.json'))
        print('Surface review',state,'see repair_order.json',flush=True)
    if report['geometry_hash'] != digest(root/'input/mesh.npz'):
        raise ValueError('Input changed during evaluation')
    if reference is not None:
        if digest(reference)!=scan['reference']:
            raise ValueError('Reference changed')
    if [digest(f) for f in paths] != frozen:
        raise ValueError('Candidate changed during evaluation')
    report['status'] = 'review' if flags else 'checked'
    dump(out/'audit.json',report)
    print(report['status'],flags,flush=True)
    return report
