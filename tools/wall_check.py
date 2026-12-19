"""Measure exposed thickness faces on ordered, closed skin meshes after readback."""
from collections import Counter
import numpy as np
import trimesh as tr
from hybridfit.ray import engine
from join_check import unit


def wall_views(parts, nodes, eyes, low, high, resolution=320, faces="walls", axis=None, min_cos=.98):
    """Return visible wall fractions for orthographic views of a local interface.

    Score thickness walls, entire buried parts, or faces parallel to a seat.
    Every part is an occluder. Parallel selection is independent of winding.
    Use the unmerged, ordered two-layer meshes from hybridfit.codec.sample.
    """
    low, high = np.asarray(low, float), np.asarray(high, float)
    if (low.shape != (3,) or high.shape != (3,) or not np.all(np.isfinite([low, high]))
            or np.any(low >= high) or resolution < 16 or not len(eyes) or not nodes):
        raise ValueError("invalid interface region or view")
    if set(nodes) - set(parts):
        raise KeyError("unknown skin")
    if faces not in ("walls", "all", "parallel") or not 0 < min_cos <= 1:
        raise ValueError("invalid surface selector")
    if faces == "parallel":
        normal = unit(axis)
    tags, keys = [], list(parts)
    for i, (name, mesh) in enumerate(parts.items()):
        label = np.zeros(len(mesh.faces), int)
        if name in nodes and faces == "parallel":
            selected = np.abs(mesh.face_normals @ normal) >= min_cos
            if not selected.any():
                raise ValueError("no parallel faces on " + name)
            label[selected] = i + 1
        elif name in nodes and faces == "all":
            label[:] = i + 1
        elif name in nodes:
            if len(mesh.vertices) % 2:
                raise ValueError("expected two ordered layers")
            back = mesh.faces >= len(mesh.vertices) // 2
            wall = back.any(1) & ~back.all(1)
            if not wall.any() or not back.all(1).any() or not (~back).all(1).any():
                raise ValueError("cannot classify skin " + name)
            label[wall] = i + 1
        tags.append(label)
    labels = np.concatenate(tags)
    all_mesh = tr.util.concatenate(list(parts.values()))
    scene = engine(all_mesh)
    center = (low + high) / 2
    rows = []
    for eye in eyes:
        z = unit(eye)
        x = unit(np.cross(np.eye(3)[np.argmin(abs(z))], z))
        y = np.cross(z, x)
        u, v = abs(np.stack([x, y])) @ ((high - low) / 2)
        grid = (np.arange(resolution) + .5) * (2 / resolution) - 1
        xx, yy = np.meshgrid(grid * u, grid * v)
        origin = center + z * (np.max((all_mesh.vertices - center) @ z) + all_mesh.scale)
        starts = origin + xx.reshape(-1, 1) * x + yy.reshape(-1, 1) * y
        ids, rays, points = scene.intersects_id(starts, np.tile(-z, (len(starts), 1)),
                                                multiple_hits=False, return_locations=True)
        inside = ((points >= low) & (points <= high)).all(axis=1)
        hits = int(inside.sum())
        seen = labels[ids[inside]]
        counts = {keys[i - 1]: int(k) for i, k in Counter(seen).items() if i}
        wall_hits = sum(counts.values())
        rows.append(dict(selector=faces, eye=z.tolist(), hits=hits, walls=wall_hits, owners=counts,
                         fraction=wall_hits / hits if hits else None))
    return rows


def wall_gate(parts, regions, state):
    if not regions:
        return
    rows = {}
    for reg in regions:
        cfg = dict(reg)
        name = cfg.pop("name")
        limit = float(cfg.pop("max_fraction"))
        if not name or name in rows or not 0 <= limit < 1:
            raise ValueError("invalid wall budget or duplicate name")
        rows[name] = wall_views(parts, **cfg)
        if any(v["fraction"] is None or v["fraction"] > limit for v in rows[name]):
            state["issues"].append("wall:" + name)
    state["walls"] = rows
