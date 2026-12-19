# Besiege LowPoly | xsd
"""Retest source visibility, then score only confirmed first hits. Never edit the audit."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import trimesh as tr
from autoview import sphere
from detail_review import first, choose
from hybridfit.codec import load, dump
from hybridfit.ray import engine
from parts import digest
from paired_views import snapshot


def retest(src, mesh, mapping, cfg, details, seed, pairs=24):
    if pairs < 3:
        raise ValueError('Use at least three direction pairs')
    pieces = mapping['piece']
    if len(pieces) != len(src.faces):
        raise ValueError('Source mapping mismatch')
    names = list(mesh)
    counts = [len(m.faces) for m in mesh.values()]
    owners = np.repeat(names, counts)
    dst = tr.util.concatenate(list(mesh.values()))
    size = 2*(src.scale + dst.scale + np.linalg.norm(src.centroid-dst.centroid))
    trees = engine(src), engine(dst)
    rows, ids, indices = [], [], []
    for check in cfg['detail_checks']:
        name = check['name']
        record = details['regions'][name]
        parts = set(check.get('nodes', []))
        parts.update(k for k in names if k.split('_')[0] in check.get('prefixes', []))
        if not parts or parts-set(names):
            raise ValueError('Unmatched detail assignment')
        mask = choose(mapping, check['select'])
        for info in record['pieces']:
            if info['views']:
                continue
            ix = np.flatnonzero(mask & (pieces == info['piece']))
            if not len(ix):
                raise ValueError('Missing mapped source piece')
            indices.extend([len(rows)]*len(ix))
            ids.extend(ix)
            rows.append(dict(name=name, piece=info['piece'], faces=len(ix),
                             cover=record['source_cover'], limit=record['tolerance'],
                             rate=record['min_fraction'], expected=sorted(parts),
                             blockers=Counter(), invalid=0, views=[]))
    if not rows:
        return dict(counts={}, rows=[])
    # Hold the entire original assembly fixed. Use all face centroids in the
    # previously unseen pieces, including those beyond the original sample cap.
    pts = src.triangles_center[ids]
    indices = np.asarray(indices)
    valid = src.area_faces[ids] > 0
    cover = np.asarray([r['cover'] for r in rows])[indices]
    lights = sphere(pairs, seed+'/independent-visibility')
    for eye in np.vstack([lights,-lights]):
        origin = pts + size*eye
        rays = np.broadcast_to(-eye, origin.shape).copy()
        face, ref = first(trees[0], origin, rays)
        dist = np.linalg.norm(ref-pts, axis=1)
        seen = valid & (face >= 0) & (dist <= cover)
        blocked = valid & (face >= 0) & ~seen
        for (i, blocker), n in Counter(zip(indices[blocked], pieces[face[blocked]])).items():
            rows[i]['blockers'][str(blocker)] += n
        for i,n in Counter(indices[~valid | (face < 0)]).items():
            rows[i]['invalid'] += n
        if not seen.any():
            continue
        selected = np.flatnonzero(seen)
        hit, locations = first(trees[1], origin[seen], rays[seen])
        errors = np.linalg.norm(ref[seen]-locations, axis=1)
        labels = np.where(hit >= 0, owners[hit], '<miss>')
        for i in np.unique(indices[seen]):
            row = rows[i]
            use = np.flatnonzero(indices[seen] == i)
            owner_ok = np.isin(labels[use], row['expected'])
            depth_ok = errors[use] <= row['limit']
            correct = owner_ok & depth_ok
            n = int(correct.sum())
            j = use[np.argmax(~correct)]
            row['views'].append(dict(eye=eye.tolist(), tested=len(use), passed=n,
                                     failed=n < row['rate']*len(use),
                                     ownership_only=int((~owner_ok & depth_ok).sum()),
                                     depth_fail=int((~depth_ok).sum()),
                                     example_face=int(ids[selected[j]]), first=str(labels[j])))
    for row in rows:
        if row['views']:
            row['result'] = 'new_failure' if any(v['failed'] for v in row['views']) else 'visible_pass'
        elif row['blockers']:
            row['result'] = 'occluded_in_sample'
        else:
            row['result'] = 'unresolved'
    return dict(counts=dict(Counter(r['result'] for r in rows)), rows=rows)


def run(root, protocol, folder, audit_dir, pairs):
    from visual import inventory
    cfg, _, _ = inventory(root, protocol)
    paths = [folder/p for p in ('skins.json','skins.blocks.xml','all.glb')]
    paths += [protocol,protocol.with_name('plan.json'),root/'input/mesh.npz',
              root/'inventory/faces.npz',root/'inventory/inventory.json',root/'input/input.json']
    audit = load(audit_dir/'audit.json')
    if audit.get('comparison') == 'save_vs_preview':
        raise ValueError('Retest the actual saved geometry separately')
    paths.extend([audit_dir/'details.json',audit_dir/'audit.json'])
    frozen = [digest(p) for p in paths]
    if (frozen[:5] != audit['input_hashes'] or frozen[5] != audit['geometry_hash']
            or frozen[6:9] != audit['additional_hashes'][-3:]
            or digest(audit_dir/'details.json') != audit['details']['sha256']):
        raise ValueError('Stale input or audit')
    meshes, _ = snapshot(folder)
    with np.load(paths[5]) as a, np.load(paths[6]) as mapping:
        src = tr.Trimesh(a['v'],a['f'],process=False)
        report = retest(src, meshes, mapping, cfg, load(audit_dir/'details.json'), audit['seed'], pairs)
    if [digest(p) for p in paths] != frozen:
        raise ValueError('Changed input')
    report.update(hashes=frozen, seed=audit['seed'], pairs=pairs,
                  audit=digest(audit_dir/'audit.json'), original_status=audit['status'])
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'protocol','folder','audit_dir','output'):
        cli.add_argument(key, type=Path)
    cli.add_argument('--pairs',type=int,default=24)
    args = vars(cli.parse_args())
    path = args.pop('output')
    if path.exists():
        cli.error('Use a new output file')
    result = run(**args)
    dump(path,result)
    print(result['counts'])
    if any(k != 'visible_pass' for k in result['counts']):
        raise SystemExit(2)
