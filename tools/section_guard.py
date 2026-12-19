# Besiege LowPoly | xsd
"""Compare radial profiles on fixed datums, including non-circular sections."""
import numpy as np
import trimesh as tr
from hybridfit.ray import engine, cast
from autoview import rng_for


def basis(axis):
    z = np.asarray(axis, float)
    if z.shape != (3,) or not np.isfinite(z).all() or np.linalg.norm(z) == 0:
        raise ValueError('Invalid section axis')
    z = z / np.linalg.norm(z)
    x = np.cross(z, np.eye(3)[np.argmin(abs(z))])
    x /= np.linalg.norm(x)
    return z, x, np.cross(z, x)


def directions(axis, count, phase):
    if type(count) is not int or count < 64:
        raise ValueError('Use at least 64 radial rays')
    z, x, y = basis(axis)
    a = (np.arange(count) + phase) * (2*np.pi/count)
    return z, np.cos(a[:, None])*x + np.sin(a[:, None])*y


def sample(tree, spec, phase):
    z, radial = directions(spec['axis'], spec.get('rays', 360), phase)
    center = np.asarray(spec['center'], float)
    offsets = np.asarray(spec['stations'], float)
    radius = float(spec['radius'])
    if (center.shape != (3,) or not np.isfinite(center).all() or
            offsets.ndim != 1 or not np.isfinite(offsets).all() or
            not len(offsets) or len(set(offsets)) != len(offsets) or
            not np.isfinite(radius) or radius <= 0):
        raise ValueError('Invalid section dimensions')
    roots = center + offsets[:, None]*z
    origins = (roots[:, None] + radius*radial).reshape(-1, 3)
    rays = np.tile(radial, (len(roots), 1))
    hits = cast(tree, origins, -rays)
    distance = radius + np.sum((hits-origins)*rays, axis=1)
    distance[(distance <= 0) | (distance >= radius)] = np.nan
    return distance.reshape(len(roots), -1)


def scores(ref, profile, circular):
    # No recentering, rescaling, averaging across stations or masking new holes.
    valid = np.isfinite(ref)
    if not valid.any() or (circular and not valid.all()):
        raise ValueError('Incomplete source section. Isolate the part or measure as an open profile.')
    present = np.isfinite(profile)
    both = valid & present
    row = dict(missing=int((valid & ~present).sum()), filled=int((~valid & present).sum()))
    if both.any():
        err = abs(profile[both]-ref[both])
        row.update(mean=float(err.mean()), peak=float(err.max()))
    if circular and present.all():
        row['spread'] = float(np.ptp(profile))
        row['rms'] = float(np.std(profile))
        # Four-lobed error is common after smoothing a ring of four panels.
        theta = np.arange(len(ref))*2*np.pi/len(ref)
        row['fourth'] = float(2*abs(np.mean((profile-ref)*np.exp(4j*theta))))
    return row


def regressions(a, b):
    bad = [k for k in a if k not in b or b[k] > a[k]]
    if b['missing'] or b['filled']:
        bad.append('topology')
    return bad


def compare(source, before, after, sections, seed):
    rows = []
    for spec in sections:
        name = spec['name']
        if not name or any(r['name'] == name for r in rows):
            raise ValueError('Missing or duplicate section name')
        names = spec['nodes']
        if not names or len(set(names)) != len(names):
            raise ValueError('Empty or duplicate section members')
        if type(spec['circular']) is not bool:
            raise ValueError('Classify sections from the source first')
        src = source
        if 'groups' in spec:
            mask = np.isin(source.face_attributes['group'], spec['groups'])
            if not mask.any() or set(source.face_attributes['group'][mask]) != set(spec['groups']):
                raise ValueError('Unknown source groups')
            src = tr.Trimesh(source.vertices, source.faces[mask], process=False)
        parts = [tr.util.concatenate([g[k] for k in names]) for g in (before, after)]
        trees = list(map(engine, [src, *parts]))
        trials = []
        for phase in [0., rng_for(seed+'/section/'+name).uniform(.2, .8)]:
            profiles = [sample(t, spec, phase) for t in trees]
            for offset, (ref, a, b) in zip(spec['stations'], zip(*profiles)):
                x, y = [scores(ref, p, spec['circular']) for p in (a,b)]
                trials.append(dict(offset=offset, phase=phase, before=x, after=y,
                                   source_range=float(np.ptp(ref[np.isfinite(ref)])), failures=regressions(x, y)))
        rows.append(dict(name=name, spec=spec, trials=trials))
    return rows


def losses(rows):
    """Recompute decisions from each recorded pair on both angular grids."""
    if not rows:
        raise ValueError('Missing radial results')
    result = []
    for row in rows:
        stations = row['spec']['stations']
        trials = row['trials']
        if (not len(stations) or len(trials) != 2*len(stations)
                or [t['offset'] for t in trials] != list(stations)*2
                or any(t['phase'] != 0 for t in trials[:len(stations)])
                or not .2 <= trials[-1]['phase'] <= .8
                or any(t['phase'] != trials[-1]['phase'] for t in trials[len(stations):])):
            raise ValueError('Incomplete radial samples')
        for i, t in enumerate(trials):
            a,b = t['before'], t['after']
            for stats in (a,b):
                if not all(np.isfinite(v) and v >= 0 for v in stats.values()):
                    raise ValueError('Invalid radial statistic')
                if not {'missing','filled'} <= stats.keys():
                    raise ValueError('Missing topology counts')
                if not stats['missing']:
                    required = {'mean','peak'}
                    if row['spec']['circular']:
                        required.update(('spread','rms','fourth'))
                    if not required <= stats.keys():
                        raise ValueError('Missing section measurements')
            bad = regressions(a, b)
            if bad:
                result.append(dict(section=row['name'], index=i, metrics=bad))
    return result
