# Besiege LowPoly | Copyright (c) 2026 xsd
"""Required, source-bound structural review before loading trusted author modules."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import parts

def source(root):
    inv = root/'inventory'
    mesh = root/'input/mesh.npz'
    meta = parts.read(inv/'inventory.json')
    if meta['mapping'] != parts.digest(inv/'faces.npz') or meta['source'] != parts.digest(mesh):
        raise ValueError('Rebuild inventory from the current source')
    rows, ids = parts.partition(inv, root/'plan.json')
    with np.load(mesh) as data, np.load(inv/'faces.npz') as index:
        return rows, ids, data['v'][data['f']], index['piece']

def template(root):
    rows, ids, _, pieces = source(root)
    out = root/'structure.json'
    if out.exists():
        raise FileExistsError(out)
    ledger = []
    for i, ix in parts.batches(ids):
        ledger.append(dict(name=rows[i]['name'], components={str(k):'' for k in np.unique(pieces[ix])},
                           views=[], view_notes={}, section=None, anchors={}, features=[], relation='', neighbour='', shape='',
                           keep='', prefixes=[], count=0))
    parts.write(out, dict(manifest=parts.digest(root/'source/manifest.json'), parts=ledger))

def text(value):
    return isinstance(value, str) and value.strip().lower() not in ('', '-', '?', 'todo', 'pending', 'n/a')

def check_row(row, ix, pieces, tri, measurement, names, studying=False):
    name = row['name']
    def require(ok, message):
        if not ok:
            raise ValueError(name+' — '+message)
    comp = row['components']
    require(set(comp)=={str(k) for k in np.unique(pieces[ix])} and all(text(x) for x in comp.values()),
            'account for every connected piece, including merged details')
    views = row['views']
    dirs = np.asarray(measurement['directions'])
    require(len(set(views))>=2 and all(type(j)==int and 0<=j<len(dirs) and
            measurement['views'][j]['src'] for j in views) and
            np.linalg.matrix_rank(dirs[views],tol=1e-4)>=2, 'inspect non-collinear occupied views')
    sec = row['section']
    require(type(sec)==int and 0<=sec<len(measurement['cuts']) and measurement['cuts'][sec],
            'inspect a populated section')
    require(row['relation'] in ('continuous','step','opening','overlap','separate','free') and
            (row['neighbour'] in names-{name} if row['relation']!='free' else row['neighbour']==''),
            'specify interface and peer')
    require(all(text(row[k]) for k in ('shape','keep')), 'define construction and a feature to preserve')
    anchors = row['anchors']
    require(len(anchors)>=2 and all(text(k) for k in anchors), 'label at least two landmarks')
    pts = []
    for face, corner in anchors.values():
        require(type(face)==type(corner)==int and face in ix and 0<=corner<3,'foreign source vertex')
        pts.append(tri[face,corner])
    require(len(np.unique(pts,axis=0))==len(pts), 'coincident landmarks')
    if studying:
        return
    keys = row['prefixes']
    require(keys and len(set(keys))==len(keys) and all(text(k) and '_' not in k for k in keys)
            and type(row['count'])==int and row['count']>=len(keys),'reserve real skin prefixes and count')

def verify(root, budget, seal=False, cfg=None, studying=False):
    import feature_contract
    path = root/'structure.json'
    if not path.exists():
        raise ValueError('Missing structural review. Run observe, structure, review the parts and seal first.')
    report = root/'source'
    parts.check(SimpleNamespace(src=root/'input/mesh.npz',plan=root/'plan.json',report=report,model=None))
    ledger = parts.read(path)
    rows, ids, tri, pieces = source(root)
    measures = parts.read(report/'measure.json')
    review = parts.read(report/'review.json')['parts']
    names = {r['name'] for r in rows}
    if ledger['manifest']!=parts.digest(report/'manifest.json') or len(rows)!=len(ledger['parts']):
        raise ValueError('Stale structure or missing rows')
    owners = set()
    for i, ix in parts.batches(ids):
        r = ledger['parts'][i]
        if not (r['name']==rows[i]['name']==measures[i]['name']) or f'{i}.png' not in review[i]['evidence']:
            raise ValueError('Wrong part evidence at '+str(i))
        check_row(r, ix, pieces, tri, measures[i], names, studying)
        if owners.intersection(r['prefixes']):
            raise ValueError('Give each leaf distinct prefixes. Assign a shared skin to its primary owner.')
        owners.update(r['prefixes'])
    feature_contract.study(root, ledger['parts'], ids, tri, studying)
    if studying:
        return ledger['parts']
    protocols = feature_contract.contracts(root, ledger['parts'])
    if sum(r['count'] for r in ledger['parts'])>budget:
        raise ValueError('Structural budget exceeded')
    files = [root/'input/input.json',root/'inventory/inventory.json',report/'manifest.json',
             report/'review.json',path,Path(__file__)]
    files.extend([root/'study.lock.json',Path(__file__).with_name('quality_cycle.py')])
    state = dict(hashes=[parts.digest(p) for p in files], budget=budget, protocols=protocols)
    lock = root/'structure.lock.json'
    if seal:
        if (root/'cycle.json').exists() and (not lock.exists() or parts.read(lock)!=state):
            raise ValueError('Keep the protected cycle and start a new study for changed contracts')
        parts.write(lock,state)
        print('layout.json structure_sha256 =', parts.digest(lock))
    elif not lock.exists() or parts.read(lock)!=state or (
        cfg is not None and cfg.get('structure_sha256')!=parts.digest(lock)):
        raise ValueError('Unsealed or changed structural review, layout or budget')
    return ledger['parts']

def assign(ledger, keys):
    lookup = {p:[] for r in ledger for p in r['prefixes']}
    for k in keys:
        prefix = k.split('_')[0]
        if prefix not in lookup:
            raise ValueError('Unplanned unit '+k)
        lookup[prefix].append(k)
    result = {}
    for row in ledger:
        groups = [lookup[p] for p in row['prefixes']]
        units = sorted(sum(groups, []))
        if not all(groups) or len(units)!=row['count']:
            raise ValueError('Reconcile part count and prefixes for '+row['name']+': '+str(len(units)))
        result[row['name']] = units
    return result

def ownership_errors(ledger, meshes, triangles, ids):
    # No scale heuristic. A completely disjoint source/destination box on any axis
    # is evidence for review, even if the overall silhouette is unchanged.
    assigned = assign(ledger, meshes)
    errors = []
    for i, ix in parts.batches(ids):
        row = ledger[i]
        q = triangles[ix].reshape(-1,3)
        bounds = np.array([meshes[k].bounds for k in assigned[row['name']]])
        misses = ((bounds[:,1] < q.min(0)) | (bounds[:,0] > q.max(0))).any(axis=1)
        if misses.all():
            errors.append('disjoint source part: '+row['name'])
    return errors

def replay(root, ledger, meshes, output, preview=None):
    """Probe each feature against only its own read-back geometry, in source units."""
    import trimesh as tr
    assigned = assign(ledger, meshes)
    rows, ids, tri, _ = source(root)
    errors = ownership_errors(ledger, meshes, tri, ids)
    from feature_contract import measure
    profiles = parts.read(root/'study.lock.json')['profiles']
    results = []
    for i, ix in parts.batches(ids):
        row = ledger[i]
        pts = np.array([tri[a,b] for a,b in row['anchors'].values()])
        units = assigned[row['name']]
        local = tr.util.concatenate([meshes[k] for k in units])
        _, distance, _ = tr.proximity.closest_point_naive(local, pts)
        size = np.linalg.norm(np.ptp(tri[ix].reshape(-1,3),axis=0))
        checks = measure(local, profiles[row['name']])
        errors.extend('feature '+row['name']+' / '+c['name'] for c in checks if c['failed'])
        results.append(dict(name=row['name'],units=units,features=checks, distances=dict(zip(row['anchors'],distance.tolist())),
                            relative_max=float(distance.max()/max(size,1e-15))))
        rows[i]['units'] = units
    parts.write(output/'part-map.json',rows)
    parts.write(output/'landmarks.json',dict(lock=parts.digest(root/'structure.lock.json'),
                preview=parts.digest(preview or output/'all.glb'), parts=results, issues=errors))
    if errors:
        print('Structural review required:', errors)
    return results
