# Besiege LowPoly | Copyright (c) 2026 xsd
"""Freeze a revision pair and veto silhouette loss in any tested direction."""
import argparse
from pathlib import Path
import secrets
import numpy as np
import trimesh as tr
from autoview import frame, select, sphere
from hybridfit.codec import load, dump
from hybridfit.ray import engine
from optics import project
from paired_views import snapshot, region_keys
from parts import digest
from visual import inventory, layers_for


def measure(ref, pred):
    return dict(hit=int((ref & pred).sum()), union=int((ref | pred).sum()),
                extra=int((pred & ~ref).sum()), missing=int((ref & ~pred).sum()))


def difference(a, b):
    """No float tolerance. One lost ray matters even if the mean improves."""
    if min(a['union'], b['union']) <= 0:
        raise ValueError('Empty projection')
    return (b['hit'] * a['union'] - a['hit'] * b['union']) / (b['union'] * a['union'])


def joint_masks(fixed, trees, o, d, trace=None):
    """Occupancy is a union. Reuse identical triangles, even on grazing rays."""
    common = np.zeros(len(o), bool) if fixed is None else fixed.intersects_first(o, d) >= 0
    free = ~common
    result = []
    if free.any():
        origins, rays = o[free], d[free]
    for tree in trees:
        mask = common.copy()
        ids = tree.intersects_first(origins, rays) if free.any() else np.empty(0, dtype=int)
        mask[free] = ids >= 0
        if trace is not None:
            trace.append(ids)
        result.append(mask)
    if trace is not None:
        trace.append(free)
    return result


def attribution(ref, trace, owners):
    """First visible changed face on the occupied side of each differing ray."""
    old, new, free = trace
    target = ref[free]
    lost = (old >= 0) & (new < 0)
    gained = (new >= 0) & (old < 0)

    def count(which, ids, mask):
        labels, counts = np.unique(owners[which][ids[mask]], return_counts=True)
        return dict(zip(labels.tolist(), counts.tolist()))

    return dict(new_missing=count(0, old, lost & target), fixed_extra=count(0, old, lost & ~target),
                new_extra=count(1, new, gained & ~target), fixed_missing=count(1, new, gained & target))


def phase_check(anchor, fixed, trees, o, d, shape, count, before, after):
    """Repeat a failing view on translated pixel lattices. Never erase its original loss."""
    h, w = shape
    if min(h, w) < 2 or len(o) != h*w or count < 2:
        raise ValueError('Need two projected axes and at least two phases')
    dx, dy = (o[1]-o[0])/count, (o[w]-o[0])/count
    samples = []
    for y in range(count):
        for x in range(count):
            if x == y == 0:
                a, b = before, after
            else:
                shifted = o + x*dx + y*dy
                ref = anchor.intersects_first(shifted, d) >= 0
                if not ref.any():
                    raise ValueError('Translated view missed reference')
                old, new = joint_masks(fixed, trees, shifted, d)
                a, b = measure(ref, old), measure(ref, new)
            samples.append(dict(x=x, y=y, before=a, after=b, change=difference(a, b)))
    sums = [{k: sum(s[which][k] for s in samples) for k in ('hit', 'union')}
            for which in ('before', 'after')]
    return dict(grid=count, loss_count=sum(s['change'] < 0 for s in samples),
                pooled_change=difference(*sums), samples=samples)


def missing_depths(source, baseline, ref_ids, trace, o, d, owners):
    """Pair old first hits with their reference hits, including surfaces farther along the ray."""
    old, new, free = trace
    removed = (old >= 0) & (new < 0) & (ref_ids[free] >= 0)
    indices = np.flatnonzero(free)[removed]
    if not len(indices):
        return []
    # Reuse original hit IDs. Recasting a smaller subset can change grazing hits.
    def depths(mesh, faces):
        tri = mesh.vertices[mesh.faces[faces]]
        n = np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0])
        den = (n*d[indices]).sum(1)
        num = (n*(tri[:,0]-o[indices])).sum(1)
        return np.divide(num, den, out=np.full_like(num, np.nan), where=den != 0)
    now = depths(source, ref_ids[indices])
    prev = depths(baseline, old[removed])
    labels = owners[0][old[removed]]
    result = []
    for label in np.unique(labels):
        sel = np.flatnonzero((labels == label) & np.isfinite(now) & np.isfinite(prev))
        row = dict(panel=str(label), rays=int((labels == label).sum()), valid=len(sel))
        if len(sel):
            delta = now[sel] - prev[sel]
            i = sel[np.argmax(abs(delta))]
            j = indices[i]
            row.update(median_abs=float(np.median(abs(delta))), offset=float(now[i]-prev[i]),
                       reference=o[j]+now[i]*d[j], baseline=o[j]+prev[i]*d[j])
        result.append(row)
    return result


def axis_fan(axes, key, count):
    """Densify the neighbourhood of all source axes, independent of world pose."""
    from autoview import rng_for
    if count < 0:
        raise ValueError('Invalid fan size')
    rng = rng_for(key + '/axis-fan')
    result = []
    for i, axis in enumerate(axes):
        phase = rng.uniform(0, 2*np.pi)
        for j in range(count):
            # Uniform radial strata include small inclinations rarely hit by sphere().
            tilt = (j + rng.uniform(.2,.8)) * np.pi / (8*count)
            az = phase + j * np.pi * (3-np.sqrt(5))
            side = np.cos(az)*axes[(i+1)%3] + np.sin(az)*axes[(i+2)%3]
            result.append(np.cos(tilt)*axis + np.sin(tilt)*side)
    return np.asarray(result).reshape(-1, 3)


def inspect(source, models, pixels, key, pairs, static=None, owners=None, phases=1, fan=0):
    axes, warnings = frame(source.triangles)
    parts = [source, *models] + ([] if static is None else [static])
    bounds = np.array([np.minimum.reduce([m.bounds[0] for m in parts]),
                       np.maximum.reduce([m.bounds[1] for m in parts])])
    fixed = None if static is None else engine(static)
    span = np.linalg.norm(bounds[1] - bounds[0])
    eyes = np.vstack((axes, select(source.triangles, axes, key, count=4),
                      sphere(pairs, key + '/coverage') @ axes, axis_fan(axes, key, fan)))
    anchor, old, new = [engine(m) for m in [source, *models]]
    views = []
    for axis in eyes:
        for eye in (axis, -axis):
            o, d, shape = project(bounds, eye, pixels, 2*span)
            ref_ids = anchor.intersects_first(o, d)
            ref = ref_ids >= 0
            if not ref.any():
                raise ValueError('No reference hits. Increase resolution or subdivide region.')
            trace = []
            first, second = joint_masks(fixed, (old, new), o, d, trace)
            a, b = measure(ref, first), measure(ref, second)
            views.append(dict(eye=eye, shape=shape, before=a, after=b, change=difference(a, b),
                              differing=int((first != second).sum())))
            if phases > 1 and views[-1]['change'] < 0:
                views[-1]['diagnostic'] = phase_check(anchor, fixed, (old, new), o, d, shape, phases, a, b)
            if owners is not None and views[-1]["differing"]:
                views[-1]["panels"] = attribution(ref, trace, owners)
                if views[-1]['change'] < 0:
                    views[-1]['missing_depths'] = missing_depths(
                        source, models[0], ref_ids, trace, o, d, owners)
    return dict(bounds=bounds, warnings=warnings, views=views)


def changed(a, b):
    if set(a) != set(b):
        raise ValueError('Use the same part inventory for a seam-only revision')
    return {k for k in a if not (np.array_equal(a[k].vertices, b[k].vertices)
                                 and np.array_equal(a[k].faces, b[k].faces))}


def losses(report):
    """Recalculate from the raw pixel counts when merging the final review."""
    fails = []
    if report.get('method') != 'shared-union-v1' or report['pairs'] < 1 or report['pixels'] < 100:
        raise ValueError('Unsupported contour guard')
    fan = report.get('fan', 0)
    if not isinstance(fan, int) or fan < 0:
        raise ValueError('Invalid fan count')
    expected = 2*(7 + report['pairs'] + 3*fan)
    regions = report['regions']
    if 'all' not in regions or set(regions) != set(report['coverage']):
        raise ValueError('Incomplete contour coverage')
    edits = set(report['changed'])
    if not edits:
        raise ValueError('No geometry changes')
    universe = set(regions['all']['members'])
    members = [k for name, row in regions.items() if name != 'all' for k in row['members']]
    if not edits <= universe or set(members) != universe or len(members) != len(universe):
        raise ValueError('Incomplete part membership')
    for name, row in regions.items():
        if row['identical']:
            if edits.intersection(row['members']) or name == 'all':
                raise ValueError('Incorrect identity claim')
            continue
        if len(row['views']) != expected:
            raise ValueError('Incomplete camera set')
        for i, v in enumerate(row['views']):
            axis = np.asarray(v['eye'])
            if not np.isclose(np.linalg.norm(axis), 1.) or (i % 2 and
                    not np.allclose(axis, -np.asarray(row['views'][i-1]['eye']))):
                raise ValueError('Expected opposite viewing directions')
            for stats in (v['before'], v['after']):
                if (min(stats.values()) < 0 or stats['union'] > int(np.prod(v['shape']))
                        or stats['hit'] + stats['missing'] + stats['extra'] != stats['union']):
                    raise ValueError('Inconsistent contour counts')
            delta = difference(v['before'], v['after'])
            if delta < 0:
                fails.append(dict(region=name, index=i, eye=v['eye'], change=delta))
    ordered = sorted(fails, key=lambda r: r['change'])
    if 'section_guards' in report:
        from section_guard import losses as section_losses
        ordered.extend(section_losses(report['section_guards']))
    return ordered


def run(root, protocol, before, after, pixels=640, pairs=12, seed=None, phases=1, fan=0):
    if pixels < 100 or pairs < 1 or phases < 1:
        raise ValueError('Need additional directions and sufficient resolution')
    paths = [root/'input/mesh.npz', protocol, protocol.with_name('plan.json')]
    paths += [p/f for p in (before, after) for f in ('skins.json', 'skins.blocks.xml', 'all.glb')]
    paths += [root/'inventory/faces.npz', root/'inventory/inventory.json', root/'input/input.json']
    hashes = [digest(p) for p in paths]
    cfg, rows, ids = inventory(root, protocol)
    meshes = []
    for folder in (before, after):
        data = load(folder/'skins.json')
        if data['glb_sha256'] != digest(folder/'all.glb'):
            raise ValueError('Stale preview')
        if (folder/'author.json').exists() and load(folder/'author.json')['obj'] != cfg['obj_hash']:
            raise ValueError('Wrong source')
        geo, _ = snapshot(folder)
        if data.get('layers') != layers_for(geo, cfg):
            raise ValueError('Missing or modified groups')
        meshes.append(geo)
    edits = sorted(changed(*meshes))
    if not edits:
        raise ValueError('No geometry changes')
    with np.load(paths[0]) as raw:
        v, f = raw['v'], raw['f']
    regions = {r['name']: r for r in cfg['regions']}
    regions['all'] = None
    # An independent seed is chosen only once both drafts are frozen.
    if seed is None:
        seed = secrets.token_hex(12)
    report = dict(method='shared-union-v1', source=hashes[0], protocol=hashes[1:3], before=hashes[3:6], after=hashes[6:9],
                  seed=seed, pixels=pixels, pairs=pairs, fan=fan, phases=phases, changed=edits, coverage=list(regions), regions={})
    assigned = set()
    for name, region in regions.items():
        keys = region_keys(meshes[0], region)
        if region:
            if assigned & keys:
                raise ValueError('Duplicate membership')
            assigned.update(keys)
        elif assigned != keys:
            raise ValueError('Unassigned components')
        row = dict(identical=not set(edits).intersection(keys), members=sorted(keys))
        if not row['identical']:
            mask = np.ones(len(ids), bool) if not region else np.isin(
                ids, [i for i, r in enumerate(rows) if r['name'] in region['sources']])
            src = tr.Trimesh(v, f[mask], process=False)
            src.remove_unreferenced_vertices()
            active = set(edits) & keys
            fixed = [meshes[0][k] for k in meshes[0] if k in keys - active]
            static = tr.util.concatenate(fixed) if fixed else None
            variants = [tr.util.concatenate([g[k] for k in sorted(active)]) for g in meshes]
            owners = [np.repeat(sorted(active), [len(g[k].faces) for k in sorted(active)])
                      for g in meshes]
            row.update(inspect(src, variants, pixels, seed+name, pairs, static, owners, phases, fan))
        report['regions'][name] = row
    if cfg.get('section_guards'):
        from section_guard import compare
        full = tr.Trimesh(v, f, process=False)
        with np.load(root/'inventory/faces.npz') as inventory_map:
            full.face_attributes['group'] = inventory_map['group']
        report['section_guards'] = compare(full, *meshes, cfg['section_guards'], seed)
    if hashes != [digest(p) for p in paths]:
        raise ValueError('Inputs changed during comparison')
    report['losses'] = losses(report)
    report['status'] = 'reject' if report['losses'] else 'no_sampled_loss'
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'protocol', 'before', 'after', 'out'):
        cli.add_argument(key, type=Path)
    cli.add_argument('--pixels', type=int, default=640)
    cli.add_argument('--pairs', type=int, default=12)
    cli.add_argument('--fan', type=int, default=0, help='Additional oblique direction pairs per source axis')
    cli.add_argument('--phases', type=int, default=1, help='N by N subpixel diagnostics on failed views only')
    cli.add_argument('--seed', help='Reuse only for a replay. Omit for fresh views.')
    args = vars(cli.parse_args())
    out = args.pop('out')
    if out.exists():
        cli.error('Use a fresh path')
    result = run(**args)
    dump(out, result)
    print(result['status'], result['seed'], len(result['losses']), result['losses'][:2])
    if result['losses']:
        raise SystemExit(2)
