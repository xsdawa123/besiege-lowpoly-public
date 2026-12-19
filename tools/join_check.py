"""Compare visible depth across registered rails in aligned meshes, including saved readback."""
import argparse
import json
from pathlib import Path
import numpy as np
import trimesh as tr
from hybridfit.ray import engine, cast


def unit(v):
    v = np.asarray(v, float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) == 0:
        raise ValueError("expected nonzero finite 3-vector")
    return v / np.linalg.norm(v)


def scan(mesh, path, eye, across, half, samples=257, distance=None):
    """One transverse scan per point. The same ray origins must be used for all versions."""
    z, u = unit(eye), unit(across)
    if np.linalg.norm(np.cross(u, z)) < 1e-8:
        raise ValueError("eye and across are parallel")
    u = unit(u - z * (u @ z))
    p = np.asarray(path, float)
    if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all():
        raise ValueError("empty or invalid rail")
    if not np.isfinite(half) or half <= 0 or samples < 5 or samples % 2 == 0:
        raise ValueError("need positive half-width and odd sample count >= 5")
    if distance is None:
        distance = float(np.max(mesh.vertices @ z) - np.min(p @ z) + mesh.scale)
    v = np.linspace(-half, half, samples)
    origins = (p[:, None] + u * v[:, None] + z * distance).reshape(-1, 3)
    return (cast(engine(mesh), origins, np.tile(-z, (len(origins), 1))) @ z).reshape(len(p), -1)


def summary(depth, reference=None):
    """Report steps, including one-sided ledges. Do not reward filling a real opening."""
    a = np.asarray(depth, float)
    valid = np.isfinite(a)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] < 3:
        raise ValueError("invalid scan")
    out = dict(rays=a.size, misses=int((~valid).sum()))
    grad = np.diff(a, axis=1)
    def report(x, label):
        peaks = np.max(np.where(np.isfinite(x), abs(x), -1.), axis=1)
        ok = peaks >= 0
        out[label] = dict(rows=int(ok.sum()), p95=float(np.quantile(peaks[ok], .95)) if ok.any() else None,
                          peak=float(peaks.max()) if ok.any() else None, worst_row=int(peaks.argmax()) if ok.any() else None)
    report(grad, "jump")
    if reference is not None:
        ref = np.asarray(reference, float)
        if ref.shape != a.shape:
            raise ValueError("inconsistent grid")
        raw = np.isfinite(ref)
        out.update(new_void=int((raw & ~valid).sum()), filled=int((valid & ~raw).sum()),
                   shared=int((raw & valid).sum()))
        report(grad - np.diff(ref, axis=1), "residual")
    return out


def compare(meshes, rails, reference=None):
    if not meshes or not rails:
        raise ValueError("empty comparison")
    result = {}
    for r in rails:
        cfg = dict(r)
        key = cfg.pop("name")
        if key in result:
            raise ValueError("duplicate rail")
        eye = unit(cfg["eye"])
        if "distance" not in cfg:
            cfg["distance"] = max(float((m.vertices @ eye).max()) + m.scale for m in meshes.values()) - min(np.asarray(cfg["path"]) @ eye)
        d = {name: scan(m, **cfg) for name, m in meshes.items()}
        result[key] = {name: summary(a, d[reference] if reference is not None else None) for name, a in d.items()}
    return result


def section_gate(parts, joins, state):
    """Check specified solids along a joint. A contact elsewhere cannot pass a slice."""
    if not joins:
        return
    import shapely as sh
    results = {}
    for row in joins:
        name, a, b = row["name"], row["nodes"], row["against"]
        if not name or name in results or not a or not b or set(a).intersection(b):
            raise ValueError("need distinct named section joins and disjoint parts")
        axis = unit(row["axis"])
        start, end, limit = float(row["start"]), float(row["end"]), float(row["max_gap"])
        n = row["samples"]
        if (not np.isfinite([start, end, limit]).all() or start == end or limit < 0
                or not isinstance(n, int) or n < 3):
            raise ValueError("invalid section span, sample count or tolerance")
        offsets = np.linspace(start, end, n)

        def sections(keys):
            # Build each solid separately so overlaps cannot cancel through odd/even fill.
            out = [[] for _ in offsets]
            for key in keys:
                mesh = parts[key]
                lines, _, _ = tr.intersections.mesh_multiplane(mesh, np.zeros(3), axis, offsets)
                snap = max(mesh.scale * 1.e-10, np.finfo(float).eps)
                for i, edges in enumerate(lines):
                    if len(edges):
                        path = sh.multilinestrings(sh.linestrings(np.rint(edges / snap) * snap))
                        area = sh.build_area(path)
                        if not area.is_empty:
                            out[i].append(area)
            return [sh.union_all(group) for group in out]

        gap = sh.distance(sections(a), sections(b))
        valid = np.isfinite(gap)
        i = int(np.nanargmax(gap)) if valid.any() else None
        misses = np.flatnonzero(~valid)
        bad = np.flatnonzero(valid & (gap > limit))
        results[name] = dict(samples=n, misses=len(misses), separated=len(bad),
                             peak=float(gap[i]) if i is not None else None,
                             worst_at=float(offsets[i]) if i is not None else None,
                             missing_at=offsets[misses].tolist(), separated_at=offsets[bad].tolist())
        if len(misses) or len(bad):
            state["issues"].append("section_join:" + name)
    state["section_joins"] = results


def recess_profile(depth):
    """Largest inward departure from midpoint chords across nested sample spans."""
    a = np.asarray(depth, float)
    if not np.isfinite(a).all():
        return dict(peak=None)
    best = dict(peak=0.)
    h = a.shape[1] // 2
    while h:
        deficit = (a[:, :-2*h] + a[:, 2*h:]) * .5 - a[:, h:-h]
        i, j = np.unravel_index(deficit.argmax(), deficit.shape)
        if deficit[i, j] > best["peak"]:
            best = dict(peak=float(deficit[i, j]), worst_row=int(i), sample=int(j+h), half_span=h)
        h //= 2
    return best


def gate(parts, strips, state):
    """Gate explicitly registered continuous strips on the actual exterior, in source units."""
    if not strips:
        return
    results = {}
    for strip in strips:
        cfg = dict(strip)
        name = cfg.pop("name")
        if not name or name in results:
            raise ValueError("missing or duplicate strip name")
        keys = cfg.pop("nodes")
        limit = float(cfg.pop("max_jump"))
        if not keys or not np.isfinite(limit) or limit <= 0:
            raise ValueError("need explicit visible surfaces and finite step budget")
        surface = tr.util.concatenate([parts[k] for k in keys])
        budget = cfg.pop("max_recess", None)
        depth = scan(surface, **cfg)
        row = summary(depth)
        if budget is not None:
            budget = float(budget)
            if not np.isfinite(budget) or budget < 0:
                raise ValueError("need finite nonnegative recess limit")
            row["recess"] = recess_profile(depth)
            peak = row["recess"]["peak"]
            if peak is not None and peak > budget:
                state["issues"].append("recess:" + name)
        results[name] = row
        if row["misses"] or row["jump"]["peak"] is None or row["jump"]["peak"] > limit:
            state["issues"].append("strip:" + name)
    state["strips"] = results


def relief_gate(parts, source, strips, state):
    """Protect signed relief and depth. Use separate paired flanks for each intentional step."""
    if not strips:
        return
    rows = {}
    for strip in strips:
        cfg = dict(strip)
        name = cfg.pop("name")
        keys = cfg.pop("nodes")
        depth_limit = float(cfg.pop("max_depth_error"))
        rise_limit = float(cfg.pop("max_rise_error"))
        if not name or name in rows or not keys or not np.isfinite([depth_limit, rise_limit]).all() or min(depth_limit, rise_limit) <= 0:
            raise ValueError("invalid feature profile")
        m = tr.util.concatenate([parts[k] for k in keys])
        x, y = (scan(mesh, **cfg) for mesh in (source, m))
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            rows[name] = dict(incomplete=True)
            state["issues"].append("coverage:" + name)
            continue
        n = max(1, x.shape[1] // 5)
        def rise(t):
            return np.median(t[:, -n:], axis=1) - np.median(t[:, :n], axis=1)
        a, b = rise(x), rise(y)
        delta = float(np.max(abs(a - b)))
        loss = float(np.max(abs(x - y)))
        flips = int(((abs(a) > rise_limit) & (a * b <= 0)).sum())
        rows[name] = dict(depth_error=loss, rise_error=delta, reversed=flips,
                          raw_rise=float(np.median(a)), actual_rise=float(np.median(b)))
        if flips or delta > rise_limit or loss > depth_limit:
            state["issues"].append("relief:" + name)
    state["relief"] = rows


def crown_gate(parts, arc, cfg, state):
    """Verify a full cap on a mirrored arc chain, distinct from an added overlying plate."""
    if cfg is None:
        return
    if not cfg["nodes"] or not np.isfinite(cfg["half"]) or cfg["half"] <= 0:
        raise ValueError("invalid cap width")
    limit = float(cfg["max_jump"])
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("invalid step limit")
    rim = arc.actual()[0, :, -1]
    rail = (rim[:, :-1, None] + np.diff(rim, axis=1)[:, :, None] *
            np.linspace(0, 1, 23)[None, None, :, None]).reshape(-1, 3)
    mesh = tr.util.concatenate([parts[k] for k in dict.fromkeys(arc.pos + arc.neg + cfg["nodes"])])
    center = (rim.min((0, 1)) + rim.max((0, 1))) / 2
    center[0] = 0.
    across = rail - center
    across[:, 1] = 0.
    across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1.e-12)
    pp = rail[:, None] + across[:, None] * np.linspace(-cfg["half"], cfg["half"], 241)[:, None]
    cloud = np.concatenate([pp, pp * [-1, 1, 1]]) + [arc.mid, 0., 0.]
    origins = cloud.reshape(-1, 3).copy()
    origins[:, 1] = mesh.bounds[1, 1] + mesh.scale
    depth = cast(engine(mesh), origins, np.tile([0., -1., 0.], (len(origins), 1)))[:, 1]
    row = summary(depth.reshape(len(cloud), -1))
    state["crown"] = row
    if row["misses"] or row["jump"]["peak"] is None or row["jump"]["peak"] > limit:
        state["issues"].append("crown")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("rails", type=Path)
    ap.add_argument("source")
    ap.add_argument("candidates", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    meshes = {f: tr.load(f, force="mesh", process=False) for f in [args.source, *args.candidates]}
    rows = compare(meshes, json.loads(args.rails.read_text("utf-8-sig")), args.source)
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
