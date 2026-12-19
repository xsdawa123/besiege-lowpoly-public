# Besiege LowPoly | Copyright (c) 2026 xsd
"""Compare transverse supports on a measured shell and the complete assembly."""
from pathlib import Path
import argparse
import numpy as np
import trimesh as tr
from autoview import unit
from hybridfit.codec import load, dump
from paired_views import snapshot
from parts import digest


def directions(axis, across, count):
    if count < 8 or count % 4:
        raise ValueError('Use at least eight bearings in multiples of four')
    n = unit(axis)
    x = unit(np.asarray(across) - n * (n @ across))
    t = np.arange(count) * (2*np.pi/count)
    return n, np.outer(np.cos(t), x) + np.outer(np.sin(t), np.cross(n, x))


def support(mesh, n, bearings, stations):
    # Crop only by the exact station interval. Keep long triangles that straddle it.
    v = mesh.vertices @ n
    z = v[mesh.faces]
    selected = (z.max(axis=1) >= min(stations)) & (z.min(axis=1) <= max(stations))
    local = tr.Trimesh(mesh.vertices, mesh.faces[selected], process=False)
    local.remove_unreferenced_vertices()
    measured = []
    for s in stations:
        pts = tr.intersections.mesh_plane(local, n, n*s).reshape(-1, 3)
        if not len(pts):
            raise ValueError(f'No section at {s}. Check the interval and shell membership.')
        measured.append((pts @ bearings.T).max(axis=0))
    return np.asarray(measured)


def compare(ref, old, new):
    a, b = old-ref, new-ref
    growth = abs(b)-abs(a)
    j = np.unravel_index(growth.argmax(), growth.shape)
    return dict(reference=ref, before_signed=a, after_signed=b,
                before_mae=float(abs(a).mean()), after_mae=float(abs(b).mean()),
                worse=int((growth > 0).sum()), samples=int(growth.size),
                worst_change=float(growth[j]), station_index=int(j[0]), bearing_index=int(j[1]))


def run(root, before, after, plan):
    rawfile = root/'input/mesh.npz'
    idsfile = root/'inventory/faces.npz'
    files = [rawfile, idsfile] + [p/f for p in (before, after) for f in ('skins.json', 'skins.blocks.xml')]
    hashes = [digest(p) for p in files]
    inventory = load(root/'inventory/inventory.json')
    if hashes[:2] != [inventory['source'], inventory['mapping']] or plan['source'] != hashes[0]:
        raise ValueError('Source or component assignment has changed')
    axis, bearings = directions(plan['axis'], plan['across'], plan.get('bearings', 64))
    stations = np.asarray(plan['stations'], dtype=float)
    if (stations.ndim != 1 or len(stations) < 2 or not np.all(np.diff(stations) > 0)
            or not all(np.isfinite(x).all() for x in [axis, bearings, stations])):
        raise ValueError('Invalid frame or stations')
    with np.load(rawfile) as raw, np.load(idsfile) as ids:
        islands = plan['islands']
        if not islands or set(islands)-set(ids['island']):
            raise ValueError('Select measured source islands')
        mask = np.isin(ids['island'], islands)
        source = [tr.Trimesh(raw['v'], f, process=False) for f in (raw['f'][mask], raw['f'])]
    expected = load(root/'input/input.json')['hash']
    for folder in (before, after):
        if (folder/'author.json').exists() and load(folder/'author.json')['obj'] != expected:
            raise ValueError('Draft belongs to a different source')
    models = [snapshot(p)[0] for p in (before, after)]
    members = set(plan['panels'])
    if not members or set(models[0]) != set(models[1]) or members-set(models[0]):
        raise ValueError('Missing member or mismatched panel inventory')
    report = dict(plan=plan, hashes=hashes, bearings=bearings)
    for name, ref, keys in zip(('shell','assembly'), source, (members, set(models[0]))):
        meshes = [ref] + [tr.util.concatenate([g[k] for k in sorted(keys)]) for g in models]
        report[name] = compare(*(support(m, axis, bearings, stations) for m in meshes))
    report['attachment_extension'] = report['assembly']['reference'] - report['shell']['reference']
    if hashes != [digest(p) for p in files]:
        raise ValueError('Inputs changed during section analysis')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('root', 'before', 'after', 'plan', 'out'):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('Choose a fresh report path')
    result = run(args.root, args.before, args.after, load(args.plan))
    dump(args.out, result)
    for key in ('shell','assembly'):
        row = result[key]
        print(key, row['before_mae'], row['after_mae'], row['worse'], '/', row['samples'])
