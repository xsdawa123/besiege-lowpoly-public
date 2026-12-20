# Besiege LowPoly | Copyright (c) 2026 xsd
"""Source first, feature by feature. Local evidence is never a release decision."""
from pathlib import Path
import hashlib
import json
import numpy as np
import trimesh as tr
from parts import read, write, digest
from structure import text, source, assign
from hybridfit.ray import engine

KINDS = {'edge','surface','ridge','pocket','through'}
DEPTH = {'ridge','pocket','through'}


def active(root):
    return read(root/'inventory/inventory.json').get('local_review') == 1


def template(root):
    path = root/'structure.json'
    s = read(path)
    for row in s['parts']:
        row.update(merge_reasons={}, priority=None, budget_basis='', isolation='')
    write(path,s)


def problems(row, pieces, islands):
    # Material splits can be crossed only with evidence of actual mesh connectivity.
    name = row['name']
    errors = []
    traced, seen, kinds = set(), set(), set()
    for feature in row['features']:
        key = feature['name']
        kind = feature.get('kind')
        kinds.add(kind)
        faces = [row['anchors'][k][0] for k in feature['trace']]
        ids = {str(pieces[i]) for i in faces}
        traced.update(ids)
        if len({islands[i] for i in faces}) != 1:
            errors.append(key+' crosses disconnected geometry')
        if len(ids)>1 and not text(feature.get('boundary_basis')):
            errors.append(key+' crosses material/piece boundaries without evidence')
        trace = tuple(feature['trace'])
        if min(trace, trace[::-1]) in seen:
            errors.append(key+' reuses a feature in reverse or unchanged')
        seen.add(min(trace, trace[::-1]))
        if kind not in KINDS or not text(feature.get('profile_note')):
            errors.append(key+' missing kind or profile observation')
        if kind in DEPTH and len(feature.get('windows',[]))<2:
            errors.append(key+' needs frontal and oblique depth windows')
        if str(pieces[feature['check'][1]]) not in ids:
            errors.append(key+' withheld section on unrelated piece')
    reasons = row.get('merge_reasons',{})
    if set(reasons)!=set(row['components'])-traced or not all(text(x) for x in reasons.values()):
        errors.append('explain each untraced piece individually: '+str(sorted(set(row['components'])-traced)))
    if len(set(reasons.values()))!=len(reasons):
        errors.append('repeated merge disposition')
    if row['relation']=='opening' and not kinds.intersection({'pocket','through'}):
        errors.append('opening without negative-space evidence')
    if row.get('priority') not in ('structure','feature','trim') or not text(row.get('budget_basis')):
        errors.append('missing priority or budget basis')
    if not text(row.get('isolation')):
        errors.append('inspect isolated part, back and adjacent layers')
    return [name+' / '+e for e in errors]


def vector(x):
    a = np.asarray(x,float)
    if a.shape!=(3,) or not np.isfinite(a).all():
        raise ValueError('Use finite 3D coordinates')
    return a


def unit(x):
    v = vector(x)
    if np.linalg.norm(v)<1e-8:
        raise ValueError('Degenerate frame')
    return v/np.linalg.norm(v)


def scene(tri, labels):
    m = tr.Trimesh(tri.reshape(-1,3),np.arange(len(tri)*3).reshape(-1,3),process=False)
    return engine(m), m.bounds, np.asarray(labels)


def rays(window, bounds, size=33):
    eye = unit(window['eye'])
    c = vector(window['center'])
    rim = vector(window['rim'])
    side = unit(np.cross(window['up'],eye))
    up = np.cross(eye,side)
    span = np.asarray(window['span'],float)
    if span.shape!=(2,) or not np.isfinite(span).all() or span.min()<=0:
        raise ValueError('Window requires positive width and height')
    uv = (rim-c) @ np.array([side,up]).T
    if (abs(uv)>span/2).any() or np.linalg.norm(uv/span)<2/size:
        raise ValueError('Separate rim from center and keep both inside the window')
    x,y = np.meshgrid(np.linspace(-.5,.5,size),np.linspace(.5,-.5,size))
    grid = c+x.ravel()[:,None]*span[0]*side+y.ravel()[:,None]*span[1]*up
    distance = np.linalg.norm(bounds-c,axis=1).max()+span.max()
    return np.vstack([c,rim-eye*((rim-c)@eye),grid])+eye*distance, -eye


def shoot(target, origins, direction):
    tree,_,labels = target
    hit, ix, faces = tree.intersects_location(origins,np.broadcast_to(direction,origins.shape).copy(),
                                               multiple_hits=False)
    depth = np.full(len(origins),np.inf)
    owner = np.full(len(origins),-1,int)
    depth[ix] = (hit-origins[ix])@direction
    owner[ix] = labels[faces]
    return depth,owner


def polarity(depth, kind, tol):
    if not np.isfinite(depth[1]):return False
    if kind=='through':return not np.isfinite(depth[0])
    if not np.isfinite(depth[0]):return False
    return {'pocket':depth[0]-depth[1]>tol, 'ridge':depth[1]-depth[0]>tol}.get(kind,True)


def compare(a,b,tol,size=33):
    """Keep exact witness rays. Ignore only sub-tolerance shifts of boundary pixels."""
    from scipy.ndimage import minimum_filter, maximum_filter
    ref,src = a
    dst,owner = b
    va,vb = np.isfinite(ref),np.isfinite(dst)
    both = va & vb
    change = np.zeros(len(ref))
    change[both] = dst[both]-ref[both]
    # A one-pixel shift on a discontinuity is allowed only if a neighbouring
    # source ray matches the actual depth. No such allowance on the witnesses.
    bad = (va!=vb) | (abs(change)>tol)
    if size:
        x = ref[2:].reshape(size,size)
        lo,hi = minimum_filter(x,3),maximum_filter(x,3)
        if (lo!=hi).any():
            window = np.lib.stride_tricks.sliding_window_view(np.pad(x,1,mode='edge'),(3,3))
            y = dst[2:,None,None].reshape(size,size,1,1)
            with np.errstate(invalid='ignore'):
                match = ((window==y) | (abs(window-y)<=tol)).any(axis=(2,3))
            bad[2:] &= ~match.ravel()
    stolen = both & (src!=owner) & (abs(change)>tol)
    classes = dict(leak=va&~vb, filled=~va&vb, too_deep=change>tol,
                   too_shallow=change< -tol, wrong_layer=stolen)
    stats = {k:int((v&bad).sum()) for k,v in classes.items()}
    witnesses = np.flatnonzero((src[:2]!=owner[:2]) & both[:2])
    failed = np.flatnonzero(bad)
    return dict(counts=stats,wrong_witness=witnesses.tolist(),bad=int(len(failed)),
                peak=float(np.max(abs(change))),sample=failed[:12].tolist(),
                failed=bool(len(failed) or len(witnesses)))


def inspect_window(ref, model, w, kind, tol, target, whole=False):
    span=np.asarray(w['span'],float)
    size=33
    # Never silently make the spatial slack larger than the physical tolerance.
    if not np.isfinite(tol) or tol<=0:raise ValueError('Invalid tolerance')
    bounds = ref[1] if model is None else np.vstack([ref[1],model[1]])
    o,d = rays(w,bounds,size)
    a=shoot(ref,o,d)
    if not whole and (not polarity(a[0],kind,tol) or target not in a[1][:2]):
        raise ValueError('Source does not confirm the claimed rim, depth sign or owner')
    if model is None:return
    b=shoot(model,o,d)
    result=compare(a,b,tol,size if np.linalg.norm(span)/(size-1)<=tol else 0)
    from feature_watch import refine
    result['adaptive']=refine(ref,model,o,d,size,tol)
    if result['adaptive']['failed']:result['failed']=True
    if not whole and not polarity(b[0],kind,tol):
        result.update(failed=True,lost_shape=kind)
    def witness(values):
        return [float(v) if np.isfinite(v) else None for v in values[:2]]
    result.update(reference=witness(a[0]),candidate=witness(b[0]),
                  ray_origin=o[0].tolist(),direction=d.tolist(),
                  graded='assembly' if whole else 'local')
    return result


def group_indices(row,f,names):
    peers = f.get('include',[])
    if not isinstance(peers,list) or not set(peers)<=set(names):
        raise ValueError('Unknown interface peers for '+row['name'])
    return tuple(sorted({names.index(k) for k in peers+[row['name']]}))


def local_source(tri,ids,group):
    mask=np.isin(ids,group)
    return scene(tri[mask],ids[mask])


def atlas(root,ledger,tri,ids):
    """An isolated profile front, reverse, oblique and same oblique in context."""
    from PIL import Image
    dest=root/'profiles'
    dest.mkdir(exist_ok=True)
    full=scene(tri,ids)
    manifest=[]
    for i,row in enumerate(ledger):
        local=local_source(tri,ids,[i])
        for j,f in enumerate(row['features']):
            pts=np.array([tri[tuple(row['anchors'][k])] for k in f['trace']])
            if len(pts)<3 or np.linalg.matrix_rank(pts-pts[0])<2:
                raise ValueError(row['name']+' / '+f['name']+' needs a non-linear trace')
            _,_,basis=np.linalg.svd(pts-pts.mean(0),full_matrices=False)
            v=unit(f['windows'][0]['eye']) if f.get('windows') else basis[-1]
            up=np.eye(3)[np.argmin(abs(v))]
            e=unit(v+np.cross(v,up)*.85)
            im=Image.new('RGB',(4*176,176),'white')
            center=(pts.min(0)+pts.max(0))/2
            span=np.linalg.norm(np.ptp(pts,axis=0))*1.5
            for k,(target,eye) in enumerate([(local,v),(local,-v),(local,e),(full,e)]):
                a=unit(np.cross(up,eye))
                b=unit(np.cross(eye,a))
                y,x=np.mgrid[-87.5:88:1,-87.5:88:1]
                o=center+eye*(np.linalg.norm(full[1]-center,axis=1).max()+span)
                origins=o+span/176*(x.ravel()[:,None]*a-y.ravel()[:,None]*b)
                depth,label=shoot(target,origins,-eye)
                valid=np.isfinite(depth)
                rgb=np.full((len(depth),3),243,np.uint8)
                if valid.any():
                    z=depth[valid]
                    shade=np.clip(.92-(z-z.min())/span,.28,1)
                    color=np.where((label[valid]==i)[:,None],[125,188,210],[190,177,152])
                    rgb[valid]=(shade[:,None]*color).astype('uint8')
                im.paste(Image.fromarray(rgb.reshape(176,176,3)),(k*176,0))
            path=dest/f'{i}-{j}.png'
            im.save(path)
            manifest.append(dict(row=row['name'],feature=f['name'],file=path.name,sha=digest(path)))
    write(dest/'index.json',dict(input=atlas_input(root,ledger),images=manifest))


def atlas_input(root,ledger):
    specs=[(r['name'],r['anchors'],[(f['name'],f['trace'],f.get('windows')) for f in r['features']]) for r in ledger]
    return hashlib.sha256(json.dumps([digest(root/'input/mesh.npz'),digest(root/'plan.json'),specs],
                                     sort_keys=True).encode()).hexdigest()


def validate(root,ledger,check_atlas=True):
    _,ids,tri,pieces=source(root)
    with np.load(root/'inventory/faces.npz') as index:
        islands=index['island']
    names=[r['name'] for r in ledger]
    issues=[]
    for i,row in enumerate(ledger):
        issues.extend(problems(row,pieces,islands))
        for f in row['features']:
            group=group_indices(row,f,names)
            if f.get('windows') and f.get('kind') in KINDS:
                directions=np.array([unit(w['eye']) for w in f['windows']])
                if np.linalg.matrix_rank(directions,tol=1e-4)<2:
                    issues.append(row['name']+' / '+f['name']+' needs distinct axes')
                ref=local_source(tri,ids,group)
                for w in f['windows']:
                    try:inspect_window(ref,None,w,f['kind'],f['tolerance'],i)
                    except ValueError as ex:issues.append(row['name']+' / '+f['name']+' / '+str(ex))
    if check_atlas and read(root/'inventory/inventory.json').get('feature_watch'):
        from feature_watch import review
        issues.extend(review(root,ledger,tri,ids,pieces))
    if check_atlas:
        path=root/'profiles/index.json'
        if not path.exists():
            issues.append('Run profiles and inspect the contact sheets first')
        else:
            info=read(path)
            if (info['input']!=atlas_input(root,ledger) or len(info['images'])!=sum(len(r['features']) for r in ledger)
                or any(digest(path.parent/item['file'])!=item['sha'] for item in info['images'])):
                issues.append('Stale profile evidence')
    if issues:
        write(root/'study-issues.json',issues)
        raise ValueError(f'{len(issues)} issues in study-issues.json: {issues[:3]}')


def allocate(ledger,limit):
    """One minimum per observed leaf, then distribute proposed extras by observed work."""
    if limit<len(ledger):
        raise ValueError('Budget below observed leaf count. Review legitimate mergers before allocating.')
    weights=[]
    for r in ledger:
        complexity=sum(1+int(f['kind'] in DEPTH)+.25*(len(f['trace'])-3) for f in r['features'])
        weights.append(complexity*{'structure':3,'feature':2,'trim':1}[r['priority']])
    quota=np.array(weights)*(limit-len(ledger))/sum(weights)
    counts=np.floor(quota).astype(int)+1
    counts[np.argsort(-(quota%1),kind='stable')[:limit-int(counts.sum())]]+=1
    return {r['name']:int(n) for r,n in zip(ledger,counts)}


def mapping(root,ledger):
    main,fine=[read(root/k/'protocol.json') for k in ('main','fine')]
    routes=main.get('feature_units',{})
    if routes!=fine.get('feature_units') or set(routes)!={r['name'] for r in ledger}:
        raise ValueError('Bind features to the same actual skins in both protocols')
    if main.get('light_windows')!=fine.get('light_windows'):
        raise ValueError('Inconsistent lighting protocol')
    for row in ledger:
        table=routes[row['name']]
        if set(table)!={f['name'] for f in row['features']}:
            raise ValueError('Unbound features in '+row['name'])
        for keys in table.values():
            if (not isinstance(keys,list) or not keys or len(set(keys))!=len(keys)
                or any(k.split('_')[0] not in row['prefixes'] for k in keys)):
                raise ValueError('Invalid feature skin ownership '+row['name'])
    return routes


def run(root,ledger,geo,only=None,assembly=False):
    from feature_contract import measure
    _,ids,tri,_=source(root)
    profiles=read(root/'study.lock.json')['profiles']
    routes=mapping(root,ledger)
    names=[r['name'] for r in ledger]
    if only and only not in names:raise ValueError('Unknown part '+only)
    required={i for i,r in enumerate(ledger) if not only or r['name']==only}
    for i in list(required):
        for f in ledger[i]['features']:required.update(group_indices(ledger[i],f,names))
    selected=[ledger[i] for i in sorted(required)]
    prefixes={p for r in selected for p in r['prefixes']}
    keys=[k for k in geo if k.split('_')[0] in prefixes] if only else list(geo)
    owned=assign(selected,keys)
    def target(group):
        chunks=[(geo[k].triangles,i) for i in group for k in owned[names[i]]]
        return scene(np.concatenate([q for q,i in chunks]),np.repeat([i for q,i in chunks],[len(q) for q,i in chunks]))
    full=None
    results=[]
    for i,row in enumerate(ledger):
        name=names[i]
        if only and name!=only:continue
        for f,profile in zip(row['features'],profiles[name],strict=True):
            units=routes[name][f['name']]
            if not set(units)<=set(owned[name]):
                raise ValueError('Missing bound skin '+name+' / '+f['name'])
            m=tr.util.concatenate([geo[k] for k in units])
            trace=measure(m,[profile])[0]
            checks=[]
            if f.get('windows') and f.get('kind') in KINDS:
                group=group_indices(row,f,names)
                ref=local_source(tri,ids,group)
                dst=target(group)
                for w in f['windows']:
                    checks.append(inspect_window(ref,dst,w,f['kind'],f['tolerance'],i))
                    if assembly:
                        if full is None:full=scene(tri,ids),target(range(len(names)))
                        checks.append(inspect_window(*full,w,f['kind'],f['tolerance'],i,True))
            results.append(dict(part=name,feature=f['name'],units=units,trace=trace,windows=checks,
                                failed=trace['failed'] or any(x['failed'] for x in checks)))
    failed=[r['part']+' / '+r['feature'] for r in results if r['failed']]
    return dict(status='needs_local_repair' if failed else 'local_clear',failed=failed,
                assembly=assembly,only=only,results=results)


def panel_folds(geo,records):
    """Positive enclosed volume can hide a reversed cell at the end of a strip."""
    from flowlines import orientation
    issues={}
    for key,m in geo.items():
        fold=orientation(m,records[key]['grid'])
        if fold:
            issues[key]=dict(count=fold['count'],point=fold['point'].tolist())
    return issues


def stage(root,ledger,records,factor,dest,only=None):
    from hybridfit.codec import write_records
    from residual import readback
    from tempfile import TemporaryDirectory
    from curve_review import unplanned
    with TemporaryDirectory(dir=root) as temp:
        path=Path(temp)
        write_records(path,records,factor)
        geo=dict(zip(*readback(path)[::-1],strict=True))
        # Use the complete readback as occluders even if isolated geometry fails.
        complete=only is None and read(root/'inventory/inventory.json').get('feature_watch')==1
        result=run(root,ledger,geo,only,assembly=complete)
        result['scope']='local_with_context' if complete else 'local_only'
        result['folds']=panel_folds(geo,records)
        for key in result['folds']:
            result['status']='needs_local_repair'
            result['failed'].append(key+' / reversed cell')
    if not only:
        missing=unplanned(records,read(root/'main/protocol.json'))
        if missing:
            result.update(status='needs_local_repair',unplanned=missing)
    dest.mkdir(exist_ok=True)
    from hybridfit.codec import dump
    if complete:
        from context_review import scan
        _,ids,tri,_=source(root)
        result['context_diagnostics']=scan(tri,ids,[r['name'] for r in ledger],geo,dest)
    result['silhouettes']=silhouettes(root,ledger,geo,only,dest)
    for name,stats in result['silhouettes'].items():
        if stats['failed']:
            result['failed'].append(name+' / silhouette')
            result['status']='needs_local_repair'
    dump(dest/'local-review.json',result)
    # Finish independent measurements even if feature windows already require repair.
    # Never assemble an incomplete selection, or authorize a diagnostic candidate.
    if only is None:
        from surface_checkpoint import run as surface_check
        cfg=read(root/'main/protocol.json')
        report=surface_check(root,geo,records,factor,dest/'surface',cfg)
        result['surface_checks']=report['checks']
        dump(dest/'local-review.json',result)
    if result['status']!='local_clear':
        raise ValueError('Repair before assembly: '+str(dest/'local-review.json'))


def silhouettes(root,ledger,geo,only,dest):
    """Reuse the existing primary-part criterion, now before assembled output."""
    from visual import visible
    from PIL import Image
    _,ids,tri,_=source(root)
    selected=[r for r in ledger if not only or r['name']==only]
    prefixes={p for r in selected for p in r['prefixes']}
    owners=assign(selected,[n for n in geo if n.split('_')[0] in prefixes])
    result={}
    for i,r in enumerate(ledger):
        name=r['name']
        if only and only!=name:continue
        t=tri[ids==i]
        a=tr.Trimesh(t.reshape(-1,3),np.arange(t.size//3).reshape(-1,3),process=False)
        b=tr.util.concatenate([geo[k] for k in owners[name]])
        try:
            stats=visible(a,b,'detail'+name,144,3)
        except ValueError as ex:
            result[name]=dict(failed=True,reason=str(ex))
            continue
        worst=min(stats['views'],key=lambda v:v['iou'])
        result[name]=dict(failed=stats['iou']<.95,iou=stats['iou'],worst=worst,views=stats['views'],
                          image=f'part-{i}.png')
        eye=unit(worst['eye'])
        side=unit(np.cross(np.eye(3)[np.argmin(abs(eye))],eye))
        up=np.cross(eye,side)
        bounds=np.asarray(stats['bounds'])
        span=np.linalg.norm(bounds[1]-bounds[0])
        y,x=np.mgrid[0:224,0:224]
        o=(bounds.mean(0)+eye*span+span/210*((x.ravel()-111.5)[:,None]*side+(111.5-y.ravel())[:,None]*up))
        panels=[]
        for mesh in [a,b]:
            idx=engine(mesh).intersects_first(o,np.broadcast_to(-eye,o.shape).copy())
            mask=idx>=0
            pix=np.full((len(o),3),244,np.uint8)
            norm=mesh.face_normals[idx[mask]].copy()
            norm[norm@eye<0]*=-1
            shade=.34+.65*np.clip(norm@unit(eye-side*.55+up*.85),0,1)
            pix[mask]=shade[:,None]*[175,198,213]
            panels.append(pix.reshape(224,224,3))
        Image.fromarray(np.concatenate(panels,axis=1)).save(dest/f'part-{i}.png')
    return result


def check_partitions(root):
    """Reject duplicates including renamed or permuted source partitions before seal."""
    from parts import partition,batches
    signatures=[]
    for tag in ('main','fine'):
        _,ids=partition(root/'inventory',root/tag/'plan.json')
        signatures.append({hashlib.sha256(indices.tobytes()).digest() for _,indices in batches(ids)})
    if signatures[0]==signatures[1]:
        raise ValueError('Use distinct raw face partitions, even for one leaf. Split by meaningful surface boundaries.')
