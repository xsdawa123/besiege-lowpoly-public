# Besiege LowPoly | Copyright (c) 2026 xsd
"""Trace real wall triangles in assembled geometry, independent of raster resolution."""
import argparse
from pathlib import Path
import numpy as np
import trimesh as tr
from hybridfit.codec import dump, load
from hybridfit.ray import engine
from paired_views import snapshot, rim_edges
from parts import digest


def visible_walls(geo, records, samples=16):
    """Area estimate from local directions. Intended panel edges can be visible."""
    if samples < 4:
        raise ValueError('Need at least four samples per wall triangle')
    scene = tr.util.concatenate(list(geo.values()))
    tree, span = engine(scene), scene.scale * 2
    # Equal-area strata, with no samples exactly on mesh boundaries.
    index = np.arange(samples) + .5
    a = np.sqrt(index / samples)
    b = (index * ((np.sqrt(5) - 1) / 2)) % 1
    bary = np.column_stack([1-a, a*(1-b), a*b])
    edges, unmapped = {}, []
    offset = 0
    for key, mesh in geo.items():
        labels, ok = rim_edges(mesh, records[key])
        if not ok:
            unmapped.append(key)
        sel = np.flatnonzero((labels >= 0) & (mesh.area_faces > 0))
        if len(sel):
            triangles = mesh.triangles[sel]
            points = (bary @ triangles).reshape(-1, 3)
            facing = mesh.face_normals[sel]
            # Choose a local thickness direction using the paired inner/outer
            # vertex, then turn towards either adjacent sheet.
            n = len(mesh.vertices) // 2
            j = mesh.faces[sel, 0] % n
            thick = mesh.vertices[j] - mesh.vertices[j+n]
            tangent = thick - facing * (thick*facing).sum(1)[:, None]
            tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1.e-30)
            visible = np.zeros(len(points), bool)
            tri_ids = np.repeat(offset+sel, samples)
            for ratio in (0., .75, -.75, 3., -3.):
                direction = facing + ratio*tangent
                direction /= np.linalg.norm(direction, axis=1, keepdims=True)
                rays = np.repeat(direction, samples, axis=0)
                hit = tree.intersects_first(points + span*rays, -rays)
                visible |= hit == tri_ids
            seen = visible.reshape(len(sel), samples)
            area = mesh.area_faces[sel]
            for edge in np.unique(labels[sel]):
                ids = labels[sel] == edge
                row = dict(area=float(area[ids].sum()), sampled=int(seen[ids].size),
                           exposed=float(area[ids] @ seen[ids].mean(1)),
                           hits=int(seen[ids].sum()))
                if row['hits']:
                    row['witness'] = points.reshape(len(sel), samples, 3)[ids][seen[ids]][0]
                edges[f'{key}/{edge}'] = row
        offset += len(mesh.faces)
    return dict(edges=edges, unmapped=unmapped, panel_count=len(geo))


def compare(a, b):
    shifts = []
    for key in sorted(set(a['edges']) | set(b['edges'])):
        first, second = [v['edges'].get(key, {}).get('exposed', 0.) for v in (a, b)]
        shifts.append(dict(edge=key, before=first, after=second, growth=second-first))
    return sorted(shifts, key=lambda r: -r['growth'])


def joins(report, groups):
    # Lock the complete edge set before fitting. No cancellation between joins.
    if not groups:
        if all(report.get(k,{}).get('panel_count')==1 for k in ('before','after')):
            return {}
        raise ValueError('Empty join list')
    checks = {}
    for name, edges in groups.items():
        if not isinstance(edges, list) or not edges or len(edges) != len(set(edges)):
            raise ValueError('Need a unique edge list per join')
        scores = {}
        for tag in ('before', 'after'):
            available = report[tag]['edges']
            if set(edges) - set(available):
                raise ValueError('Unknown or unmapped edge for ' + name)
            scores[tag] = sum(available[k]['exposed'] for k in edges)
        checks[name] = dict(scores, edges=edges, increased=scores['after']>scores['before'])
    return checks


def run(before, after, samples):
    files = [d/f for d in (before, after) for f in ('skins.json', 'skins.blocks.xml')]
    hashes = [digest(f) for f in files]
    a, b = [visible_walls(*snapshot(d), samples) for d in (before, after)]
    if hashes != [digest(f) for f in files]:
        raise ValueError('Geometry changed during measurement')
    return dict(hashes=hashes, samples=samples, before=a, after=b, changes=compare(a, b))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('before', 'after', 'output'):
        parser.add_argument(k, type=Path)
    parser.add_argument('--samples', type=int, default=16)
    parser.add_argument('--joins', type=Path, help='JSON mapping of named joins to panel/edge lists')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a fresh path')
    report = run(args.before, args.after, args.samples)
    if args.joins:
        report['joins'] = joins(report, load(args.joins))
    dump(args.output, report)
    for row in report['changes'][:5]:
        print(row['edge'], row['growth'])
    if (report['before']['unmapped'] or report['after']['unmapped']
            or any(v['increased'] for v in report.get('joins', {}).values())):
        raise SystemExit(2)
