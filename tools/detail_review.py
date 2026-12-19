# Besiege LowPoly | Copyright (c) 2026 xsd
"""Check source features on the assembled exterior, independently of projected area."""
from collections import Counter
import hashlib
import numpy as np
import trimesh as tr
from hybridfit.ray import engine
from parts import batches


def choose(mapping, selection):
    # Intersection within a scope, unlike the union of selectors in a partition.
    if not selection or set(selection) - {'group', 'material', 'piece', 'island', 'patch', 'face'}:
        raise ValueError('invalid detail selector')
    mask = np.ones(len(mapping['group']), dtype=bool)
    for key, ids in selection.items():
        if key != 'face' and key not in mapping:
            raise ValueError('rebuild the inventory for ' + key)
        labels = np.arange(len(mask)) if key == 'face' else mapping[key]
        if not ids or set(ids) - set(np.unique(labels).tolist()):
            raise ValueError('empty or stale detail selector: ' + key)
        mask &= np.isin(labels, ids)
    if not mask.any():
        raise ValueError('empty intersection of detail selectors')
    return mask


def first(tree, origins, dirs):
    face = np.full(len(dirs), -1, dtype=int)
    hit = np.full_like(origins, np.nan)
    ids, rays, points = tree.intersects_id(origins, dirs, multiple_hits=False, return_locations=True)
    face[rays], hit[rays] = ids, points
    return face, hit


def directions(normals, cfg, key):
    if 'eyes' in cfg:
        eyes = np.asarray(cfg['eyes'], dtype=float)
        if eyes.ndim != 2 or eyes.shape[1] != 3 or not np.isfinite(eyes).all():
            raise ValueError('bad viewing directions')
        lengths = np.linalg.norm(eyes, axis=1)
        if np.any(lengths == 0) or len(eyes) < 2 or np.linalg.matrix_rank(eyes) < 2:
            raise ValueError('use distinct viewing angles')
        for eye in eyes / lengths[:, None]:
            yield np.broadcast_to(eye, normals.shape)
        return
    # Vary the tangent on a held-out seed. Both signs protect flipped source winding.
    phase = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 2**32 * np.pi
    t = np.cross(normals, np.eye(3)[np.argmin(abs(normals), axis=1)])
    t /= np.linalg.norm(t, axis=1)[:, None]
    u = t*np.cos(phase) + np.cross(normals, t)*np.sin(phase)
    for sign in (1, -1):
        for slope in (0, -.55, .55):
            yield (sign*normals + slope*u) / np.sqrt(1+slope*slope)


def check(src, geo, mapping, cfg, seed, prior=None):
    """Separate the visibility denominator, spatial error and ownership per small piece."""
    checks = cfg.get('detail_checks', [])
    notes = cfg.get('detail_notes', [])
    if 'piece' not in mapping:
        if checks or notes or cfg.get('workflow') == 6:
            raise ValueError('rebuild inventory for material pieces')
        return dict(status='not_registered', issues=[])
    pieces = mapping['piece']
    if not checks and not notes and cfg.get('workflow') != 6:
        return dict(status='not_registered', issues=[])
    dst = tr.util.concatenate(list(geo.values()))
    owner = np.repeat(np.arange(len(geo)), [len(m.faces) for m in geo.values()])
    names = list(geo)
    extent = 2 * (src.scale + dst.scale + np.linalg.norm(src.centroid-dst.centroid))
    raw, model = engine(src), engine(dst)
    if prior is not None:
        old_mesh = tr.util.concatenate(list(prior.values()))
        old = engine(old_mesh)
        old_names = list(prior)
        old_owner = np.repeat(np.arange(len(prior)), [len(m.faces) for m in prior.values()])
        extent = max(extent, 2*(src.scale + old_mesh.scale + np.linalg.norm(src.centroid-old_mesh.centroid)))
    claims = np.zeros(len(pieces), bool)
    records, issues = {}, []
    for n_item, item in enumerate(checks + notes):
        label = item['name']
        if not label or label in records:
            raise ValueError('duplicate or missing detail name')
        mask = choose(mapping, item['select'])
        if n_item >= len(checks):
            if (claims & mask).any() or not str(item.get('reason') or '').strip():
                raise ValueError('overlapping disposition or missing reason')
            records[label] = dict(reason=item['reason'], faces=int(mask.sum()))
            claims |= mask
            continue
        claims |= mask
        limit = float(item['tolerance'])
        rate = float(item.get('min_fraction', 1))
        cap = item.get('samples_per_piece', 128)
        if not np.isfinite(limit) or limit <= 0 or not 0 < rate <= 1 or type(cap) != int or cap < 1:
            raise ValueError('invalid detail limits')
        expected = set(item.get('nodes', []))
        for prefix in item.get('prefixes', []):
            matched = [k for k in names if k.split('_')[0] == prefix]
            if not matched:
                raise ValueError('stale detail prefix ' + prefix)
            expected.update(matched)
        if not expected or expected - set(names):
            raise ValueError('specify the expected first-hit parts for ' + label)
        rng = np.random.default_rng(int(hashlib.sha256((seed+'|'+label).encode()).hexdigest()[:16],16))
        faces = np.flatnonzero(mask)
        selected = []
        for _, idx in batches(pieces[faces]):
            selected.append(faces[idx if len(idx) <= cap else rng.choice(idx,cap,replace=False)])
        ids = np.concatenate(selected)
        pts = src.triangles_center[ids]
        normals = src.face_normals[ids].copy()
        valid = np.linalg.norm(normals, axis=1) > .9
        normals[~valid] = [0,1,0]
        permitted = np.isin(names, list(expected))
        if prior is not None:
            old_keys = item.get('baseline_nodes')
            if old_keys is not None:
                if set(old_keys)-set(prior):
                    raise ValueError('stale baseline names for ' + label)
            else:
                old_keys = set(item.get('nodes', []))
                old_keys.update(k for k in prior if k.split('_')[0] in item.get('prefixes', []))
                if not old_keys or old_keys-set(prior):
                    raise ValueError('declare baseline_nodes for changed detail ' + label)
            old_allowed = np.isin(old_names, list(old_keys))
        rows = []
        epsilon = float(item.get('source_cover', min(limit*.2, src.scale*2e-6)))
        if not 0 < epsilon <= limit:
            raise ValueError('source_cover must be positive and no greater than tolerance')
        min_distance = np.full(len(ids),np.inf)
        for eye in directions(normals, item, seed+label):
            origin = pts + eye*extent
            _, ref = first(raw, origin, -eye)
            distance = np.linalg.norm(ref-pts, axis=1)
            min_distance = np.fmin(min_distance, distance)
            visible = valid & (distance <= epsilon)
            who, hit = first(model, origin, -eye)
            errors = np.linalg.norm(hit-ref, axis=1)
            owners = np.where(who >= 0, owner[who], -1)
            good = (who >= 0) & permitted[owners] & (errors <= limit)
            previous = None
            if prior is not None:
                face, point = first(old, origin, -eye)
                previous = (face >= 0) & old_allowed[old_owner[face]] & (np.linalg.norm(point-ref, axis=1) <= limit)
            rows.append((visible, good, errors, owners, eye, previous))
        entries = []
        for piece, idx in batches(pieces[ids]):
            stats = []
            for j, (visible, good, errors, owners, eye, previous) in enumerate(rows):
                ii = idx[visible[idx]]
                if not len(ii):
                    continue
                failed = ii[~good[ii]]
                other = Counter(names[k] if k >= 0 else '<miss>' for k in owners[failed])
                finite = errors[ii][np.isfinite(errors[ii])]
                stat = dict(view=j, visible=len(ii), passed=len(ii)-len(failed),
                            peak=float(finite.max()) if len(finite) else None, failing_owners=dict(other))
                if len(failed):
                    worst = failed[np.argmax(np.nan_to_num(errors[failed],nan=np.inf))]
                    stat.update(face=int(ids[worst]), point=pts[worst].tolist(), eye=eye[worst].tolist())
                if previous is not None:
                    lost = failed[previous[failed]]
                    stat.update(before=int(previous[ii].sum()),lost=len(lost),
                                gained=int((good[ii] & ~previous[ii]).sum()))
                    if len(lost):
                        k = lost[0]
                        stat['loss_example'] = dict(face=int(ids[k]),point=pts[k].tolist(),eye=eye[k].tolist())
                stats.append(stat)
            if any(v.get('lost',0) for v in stats):
                issues.append(f'detail regression:{label}:{piece}')
            failed = not stats or any(t['passed'] < rate*t['visible'] for t in stats)
            if failed:
                issues.append(f'detail:{label}:{piece}' if stats else f'unseen:{label}:{piece}')
            nearest = float(min_distance[idx].min())
            entries.append(dict(piece=piece, sampled=len(idx), failed=failed, views=stats,
                                closest_cover=nearest if np.isfinite(nearest) else None))
        records[label] = dict(pieces=entries, tolerance=limit, min_fraction=rate, source_cover=epsilon)
    missing = np.unique(pieces[~claims]).tolist()
    if missing and cfg.get('workflow') == 6:
        issues.append('unregistered material pieces')
    if not checks:
        issues.append('no measured details')
    return dict(regions=records, unregistered=missing, uncovered_faces=int((~claims).sum()),
                issues=issues, status='review' if issues else 'sampled')


def isolated(root, groups):
    from optics import raw_mesh
    if root is None:
        raise ValueError('source project required for shell isolation')
    with np.load(root/'input/mesh.npz') as mesh:
        total = len(mesh['offsets']) - 1
    if (not groups or any(type(i) != int or not 0 <= i < total for i in groups)
            or len(set(groups)) != len(groups)):
        raise ValueError('register distinct source surface groups')
    return raw_mesh(root, groups)


def local_checks(root, src, geo, cfg, seed='review'):
    """Replay registered branch diagnostics in ordinary drafts AND on decoded saves."""
    from join_check import gate, relief_gate, section_gate
    from support_check import support_gate
    from wall_check import wall_gate
    state = dict(issues=[])
    section_gate(geo,cfg.get('section_joins',[]),state)
    gate(geo,cfg.get('continuous_strips',[]),state)
    relief_gate(geo,src,cfg.get('feature_strips',[]),state)
    wall_gate(geo,cfg.get('wall_regions',[]),state)
    if cfg.get('support_band') is not None:
        pad = dict(cfg['support_band'])
        groups = pad.pop('groups')
        support_gate(geo,isolated(root,groups),pad,state)
    state['interior'] = shell_checks(src,geo,cfg.get('interior_paths',[]),seed,root)
    state['issues'].extend('interior:'+k for k,v in state['interior'].items() if v['failed'])
    return state


def coverage(cfg, units):
    """V6 requires local measurements for every primary region, even without named OBJ groups."""
    measured = {r['name'] for r in cfg['regions'] if r.get('sections')}
    for field in ('detail_checks','interior_paths','continuous_strips','feature_strips','wall_regions','support_band'):
        entries = cfg.get(field) or []
        for row in ([entries] if isinstance(entries,dict) else entries):
            for k in row.get('nodes',[]):
                measured.add(units[k]['region'])
            for key in units:
                if key.split('_')[0] in row.get('prefixes',[]):
                    measured.add(units[key]['region'])
    issues = ['no local evidence:'+r['name'] for r in cfg['regions'] if r['primary'] and r['name'] not in measured]
    # A lone sheet has no inter-sheet joins. Only waive explicitly inapplicable
    # checks. Required source depth probes remain active for an aperture.
    exempt=cfg.get('not_applicable',{})
    if len(units)==1 and all(isinstance(exempt.get(k),str) and exempt[k].strip()
                             for k in ('probes','sweeps','seams','continuous_strips','wall_regions')):
        return issues
    if not cfg.get('probes') and not cfg.get('sweeps'):
        issues.append('no assembly probes or sweeps')
    if not any(cfg.get(k) for k in ('seams','continuous_strips','wall_regions')):
        issues.append('no measured junctions')
    return issues


def shell_checks(source, geo, plans, seed, root=None):
    """Use measured interior paths. Compare openings on isolated shells before assembly."""
    result = {}
    for row in plans:
        name = row['name']
        count = row['rays']
        path = np.asarray(row['path'],float)
        selected = row['nodes']
        if (not name or name in result or type(count) != int or count < 64
                or path.ndim != 2 or path.shape[1] != 3 or len(path)<2
                or not np.isfinite(path).all() or not selected or len(selected)!=len(set(selected))):
            raise ValueError('invalid interior ray plan')
        lengths = np.linalg.norm(np.diff(path,axis=0),axis=1)
        if (lengths<=0).any():
            raise ValueError('zero-length interior span')
        stations = np.r_[0,lengths.cumsum()]
        target = tr.util.concatenate([geo[k] for k in selected])
        reference = isolated(root,row['groups']) if 'groups' in row else source
        trees = [engine(m) for m in (reference,target)]
        rng = np.random.default_rng(int(hashlib.sha256((seed+'|'+name).encode()).hexdigest()[:16],16))
        stats = Counter()
        examples = {}
        for start in range(0,count,32768):
            n = min(count-start,32768)
            dist = rng.random(n)*stations[-1]
            origins = np.column_stack([np.interp(dist,stations,v) for v in path.T])
            tangent = np.diff(path,axis=0)/lengths[:,None]
            perp = tangent[np.searchsorted(stations[1:],dist)]
            dirs = rng.normal(size=(n,3))
            # Mix section rays and grazing rays along the cavity.
            dirs[::4] -= perp[::4]*np.sum(perp[::4]*dirs[::4],axis=1)[:,None]
            dirs /= np.linalg.norm(dirs,axis=1)[:,None]
            raw, hit = [tree.intersects_first(origins,dirs)>=0 for tree in trees]
            for reason,mask in [('new_hole',raw & ~hit), ('sealed_opening',~raw & hit),
                                ('both_open',~raw & ~hit),('both_hit',raw & hit)]:
                stats[reason]+=int(mask.sum())
                if reason in ('new_hole','sealed_opening') and mask.any() and reason not in examples:
                    i = int(np.flatnonzero(mask)[0])
                    examples[reason] = dict(origin=origins[i].tolist(),direction=dirs[i].tolist())
        result[name] = dict(count=count, samples=dict(stats), examples=examples,
                            failed=bool(examples) or not stats['both_hit'])
    return result
