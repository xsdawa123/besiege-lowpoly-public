# Besiege LowPoly | Copyright (c) 2026 xsd
"""Source landmarks before budgeting. Recheck silhouettes' interiors on decoded sheets."""
from collections import Counter
import numpy as np
import trimesh as tr
from scipy.ndimage import maximum_filter, minimum_filter1d
from feature_scan import cameras
from hybridfit.ray import engine
from profile_evidence import first_hit


def scene(mesh, pieces=None):
    if pieces is None:
        return mesh, engine(mesh), None, None
    mesh = tr.util.concatenate(list(pieces.values()))
    ids = np.repeat(np.arange(len(pieces)), [len(m.faces) for m in pieces.values()])
    return mesh, engine(mesh), ids, list(pieces)


def shoot(item, grid, eye):
    mesh, tree, ids, names = item
    o = grid.reshape(-1, 3)
    z, f = first_hit(mesh, tree, o, np.broadcast_to(-eye, o.shape).copy(), grid.shape[:-1])
    return z, f if ids is None else np.where(f >= 0, ids[f], -1)


def marks(z, step):
    # Lock the two banks to the same direction. Do not use a different extremum
    # of the trial surface to explain away a reversed crease.
    for axis in (0, 1):
        for r in (3, 8):
            left, right = [np.roll(z, i, axis) for i in (r, -r)]
            a, b = z-left, z-right
            good = np.isfinite(a+b) & (a*b > 0) & (np.maximum(abs(a),abs(b)) < 2*r*step)
            good &= minimum_filter1d(np.isfinite(z), 2*r+1, axis=axis)
            good.swapaxes(0, axis)[:r] = False
            good.swapaxes(0, axis)[-r:] = False
            strength = np.where(good, np.minimum(abs(a),abs(b)), 0)
            # Keep both signs in each spatial cell, including on a single mesh.
            for sign in (-1, 1):
                h = np.where(sign*a > 0, strength, 0)
                loc = np.argwhere((h > step*.38) & (h == maximum_filter(h, size=5)))
                cells = {}
                for i, j in loc:
                    key = (i//(3*r+5), j//(3*r+5))
                    if key not in cells or h[i,j] > cells[key][0]:
                        cells[key] = (h[i,j], int(i), int(j))
                for _, i, j in cells.values():
                    yield i, j, axis, r


def relief(z, step, target=None):
    # Distances increase away from the camera. Positive relief denotes a recess.
    if not np.isfinite(z).all():
        return dict(state='open_or_hidden')
    a, b, c = z
    sag = float(b-(a+c)*.5)
    row = dict(depth=sag, state='source')
    if target is not None:
        ref = target['depth']
        residual = sag-ref
        row.update(error=float(abs(residual)), state='matched')
        if sag*ref < 0 and abs(sag) > .25*abs(ref):
            row['state'] = 'inverted'
        elif sag*np.sign(ref) < .45*abs(ref):
            row['state'] = 'flattened'
        elif abs(residual) > max(.5*step, abs(ref)*.6):
            row['state'] = 'distorted'
    return row


def measure_marks(view, grids, items, eye, grid, step, regions):
    z, faces = grids[0]
    for i, j, axis, r in marks(z, step):
        a = np.array([i, j])
        span = np.eye(2, dtype=int)[axis]*r
        idx = tuple(np.array([a-span,a,a+span]).T)
        profile = z[idx]
        ref = relief(profile, step)
        row = dict(view=view, pixel=[j,i], axis=axis, radius=r, face=int(faces[i,j]),
                   target=ref['depth'], xyz=(grid[idx]-profile[:,None]*eye).tolist())
        if regions is not None:
            row['region'] = regions[1][regions[0][row['face']]]
        for tag, (depth,owners), item in zip(('now','prior'), grids[1:], items[1:]):
            x = depth[idx]
            result = row[tag] = relief(x, step, ref)
            result['owners'] = [item[3][k] if k>=0 else None for k in owners[idx]]
            if np.isfinite(x).all():
                # Signed displacement along eye required to match the original.
                result['toward_eye'] = (x-profile).tolist()
        if 'prior' in row:
            row['regressed'] = row['prior']['state']=='matched' and row['now']['state']!='matched'
        yield row


def transitions(z, ids, step, axis):
    """Propose scan lines from both versions, including changes inside a single owner."""
    n, h = np.roll(z, -1, axis), np.roll(ids, -1, axis)
    diff = n-z
    valid = (ids>=0) & (h>=0)
    turn = abs(np.arctan(diff/step)-np.arctan((z-np.roll(z,1,axis))/step))
    mask = ((ids!=h) | (valid & ((abs(diff)>step*.7) | (turn>np.deg2rad(12)))))
    mask.swapaxes(0,axis)[-1] = False
    return mask


def classify(source, trial):
    """Depth in coarse pixel units, sampled at 1/8 pitch across a join."""
    delta = trial-source
    missing = ~np.isfinite(trial)
    ok = np.isfinite(source).all(1)
    ok &= (np.max(abs(np.diff(source)),axis=1) < .19)
    ok &= np.max(abs(np.diff(source,n=2)),axis=1) < .018
    # The shoulders must still face the same local layer. A distant occluder
    # must not be described as a measured gap between these two skins.
    ok &= (abs(delta[:,[0,-1]]) < 1.5).all(1)
    chord = delta[:,0,None] + (delta[:,-1]-delta[:,0])[:,None]*np.linspace(0,1,trial.shape[1])
    residual = delta-chord
    abrupt = np.max(abs(np.diff(delta)),axis=1)
    # Compare slopes on either side, averaging over multiple samples.
    slope = np.arctan((trial[:,4:]-trial[:,:-4])*2)
    raw = np.arctan((source[:,4:]-source[:,:-4])*2)
    angle = np.rad2deg(abs(np.diff(slope-raw,n=1,axis=1)))
    turn = np.rad2deg(abs((slope-raw)[:,4:]-(slope-raw)[:,:-4])).max(1)
    kinds = np.full(len(trial),'clear',dtype='U16')
    kinds[(turn > 11) & (angle.max(1)>1.5)] = 'crease'
    kinds[abrupt > .16] = 'step'
    kinds[(np.max(abs(residual),axis=1)>.32) & (abrupt>.16) &
          (abs(delta[:,0]-delta[:,-1]) < .20)] = 'ridge_or_cut'
    kinds[missing.any(1)] = 'through'
    kinds[~ok] = 'unresolved'
    return kinds


def wide_gaps(view, grids, items, eye, grid, step, axis):
    """Walk across missing runs wider than a local probe, without crossing a source hole."""
    raw = grids[0][0].swapaxes(1,axis)
    depths = [z.swapaxes(1,axis) for z,_ in grids[1:]]
    names = grids[1][1].swapaxes(1,axis)
    spans = set()
    for depth in depths:
        empty = ~np.isfinite(depth)
        starts = np.argwhere(empty[:,1:] & ~empty[:,:-1])
        ends = np.argwhere(~empty[:,1:] & empty[:,:-1])
        # Skip unbounded background before the first or after the last hit.
        left = {}
        for i,x in starts:
            left.setdefault(i,[]).append(x)
        for i,y in ends:
            if i in left and left[i] and left[i][0]<y:
                x = left[i].pop(0)
                if y-x >= 2:
                    spans.add((int(i),int(x),int(y+1)))
    for i,x,y in sorted(spans):
        z = raw[i,x:y+1]
        if not np.isfinite(z).all() or np.max(abs(np.diff(z)))>1.5*step:
            continue
        if np.max(abs(np.diff(z,n=2)))>.22*step:
            continue
        def state(depth):
            d = depth[i,x:y+1]
            if not np.all(abs(d[[0,-1]]-z[[0,-1]])<1.5*step):
                return 'unresolved'
            if not np.isfinite(d).all():
                return 'through'
            return 'clear' if np.max(abs(d-z))<1.5*step else 'unresolved'
        j = (x+y)//2
        a,b = (i,j) if axis==1 else (j,i)
        keys = np.unique(names[i,[x,y]])
        row = dict(view=view,axis=axis,pixel=[b,a],point=(grid[a,b]-eye*raw[i,j]).tolist(),
                   kind=state(depths[0]), width_pixels=y-x-1,
                   owners=[items[1][3][k] for k in keys if k>=0])
        if len(depths)>1:
            row['before']=state(depths[1])
        if 'through' in (row['kind'],row.get('before')):
            yield row


def lines(view, grids, items, eye, grid, step):
    # Offset off exact triangle boundaries. Repeat the test on an interlaced
    # lattice to suppress isolated floating-point misses on touching panels.
    offsets = np.arange(-12,13)/8
    for axis in (0,1):
        mask = np.logical_or.reduce([transitions(z, ids, step, axis) for z,ids in grids[1:]])
        mask.swapaxes(0,axis)[:2] = False
        mask.swapaxes(0,axis)[-3:] = False
        ij = np.argwhere(mask)
        du = grid[1-axis,axis]-grid[0,0]
        yield from runs(wide_gaps(view,grids,items,eye,grid,step,axis))
        rows = []
        for start in range(0,len(ij),1500):
            px = ij[start:start+1500]
            center = grid[tuple(px.T)] + du*.5
            dense = center[:,None,None,:]+du*(offsets[None,:]+np.array([-.017,.017])[:,None])[...,None]
            samples = [shoot(t,dense,eye) for t in items]
            src = samples[0][0]
            def evaluate(trial):
                k = classify(src.reshape(-1,25)/step,trial.reshape(-1,25)/step).reshape(-1,2)
                return np.where(k[:,0]==k[:,1],k[:,0],'unresolved')
            now = evaluate(samples[1][0])
            before = evaluate(samples[2][0]) if len(samples)>2 else None
            for k in range(len(px)):
                old = before[k] if before is not None else None
                if now[k] in ('clear','unresolved') and old in (None,'clear','unresolved'):
                    continue
                i,j = px[k]
                z = src[k,0,12]
                if not np.isfinite(z):
                    continue
                ids = np.unique(samples[1][1][k])
                # A sample position is meaningful only relative to its source.
                profile = src[k,0]
                trial = samples[1][0][k,0]
                residual = trial-profile
                jolt = abs(np.diff(residual))
                if not np.isfinite(trial).all():
                    h = int(np.flatnonzero(~np.isfinite(trial))[0])
                elif now[k]=='crease':
                    h = 1+int(np.argmax(abs(np.diff(residual,n=2))))
                else:
                    h = int(jolt.argmax())
                pos = center[k]+du*(offsets[h]-.017)-eye*profile[h]
                row = dict(view=view,axis=axis,pixel=[int(j),int(i)],point=pos.tolist(),
                           kind=str(now[k]),owners=[items[1][3][x] for x in ids if x>=0])
                row['toward_eye'] = [float(v) if np.isfinite(v) else None for v in residual[[0,h,-1]]]
                row['offset'] = float(offsets[h]-.017)
                if old is not None:
                    row['before'] = str(old)
                rows.append(row)
        yield from runs(rows)


def runs(rows):
    """Retain one witness per contiguous run. Counts refer to probes, not defects."""
    buckets = {}
    for row in rows:
        key = (row['kind'], row.get('before'),tuple(row['owners']))
        buckets.setdefault(key, []).append(row)
    for group in buckets.values():
        # Use a sparse flood fill so memory does not scale with parts * image size.
        points = {tuple(row['pixel']):row for row in group}
        while points:
            q = [points.popitem()[1]]
            for entry in q:
                x,y = entry['pixel']
                for u in range(x-1,x+2):
                    for v in range(y-1,y+2):
                        other = points.pop((u,v),None)
                        if other is not None:
                            q.append(other)
            mid = q[len(q)//2]
            mid.update(samples=len(q))
            yield mid


def inspect(src, geo=None, previous=None, regions=None, seed='review', pixels=192):
    if previous is not None and geo is None:
        raise ValueError('A baseline requires a trial')
    # Keep exactly the same source frame as the pre-authoring pass. Vertices
    # retained by an exclusion mask must not move the cameras or the ray pitch.
    if not src.referenced_vertices.all():
        src = src.copy()
        src.remove_unreferenced_vertices()
    items = [scene(src)]
    if geo is not None:
        items.append(scene(None,geo))
    if previous is not None:
        items.append(scene(None,previous))
    views, warnings = cameras(src,pixels,'reference')
    if geo is not None:
        views += cameras(src,pixels,seed+'-check')[0][6:]
    report = dict(version=2, comparison=previous is not None, pixels=pixels, warnings=warnings, views=[], landmarks=[], lines=[])
    for view,(eye,grid,step) in enumerate(views):
        report['views'].append(dict(eye=eye.tolist(),step=float(step),
            dy=((grid[1,0]-grid[0,0])/step).tolist(),dx=((grid[0,1]-grid[0,0])/step).tolist()))
        grids = [shoot(t,grid,eye) for t in items]
        report['landmarks'].extend(measure_marks(view,grids,items,eye,grid,step,regions))
        if geo is not None:
            report['lines'].extend(lines(view,grids,items,eye,grid,step))
    if geo is not None:
        summarize(report)
    return report


def summarize(report):
    lines = report['lines']
    active = [r for r in lines if r['kind'] not in ('clear','unresolved')]
    def priority(r):
        return (['through','ridge_or_cut','step','crease'].index(r['kind']),-r['samples'])
    active.sort(key=priority)
    marks = report['landmarks']
    bad = [r for r in marks if r['now']['state']!='matched']
    bad.sort(key=lambda r:(not r.get('regressed'),r['now']['state']!='inverted',-abs(r['target'])))
    # One lead per pair or region and state. Full observations remain available.
    def leads(rows, key):
        taken = set()
        for row in rows:
            k = key(row)
            if k not in taken:
                taken.add(k)
                yield row
    report['first'] = dict(surface=list(leads(active,lambda r:(r['kind'],tuple(r['owners'])))),
                         form=list(leads(bad,lambda r:(r.get('region'),r['now']['state']))))
    report['summary'] = dict(runs=dict(Counter(r['kind'] for r in active)),
        newly_flagged=sum(r.get('before')=='clear' for r in active) if report['comparison'] else None,
        uncertain_replays=sum(r['kind']=='unresolved' for r in lines),
        landmarks=len(marks),states=dict(Counter(r['now']['state'] for r in marks)),
        regressed=sum(bool(r.get('regressed')) for r in bad) if report['comparison'] else None,
        status='hold_surface' if active or any(r['kind']=='unresolved' for r in lines)
               else 'review_form' if bad else 'no_trigger')


def queue(result, scan, audit):
    """Build a short, replayable edit list. Never replace full audit evidence or approve a model."""
    summary = result['summary']
    light = scan['shading']
    cuts = scan['cuts']['runs']
    hard = dict(folds=len(scan['folds']), cuts=len(cuts), jumps=len(light['jumps']),
                interruptions=len(light['interruptions']), turns=len(scan['risks']))
    old_pending = [k for k in ('reference', 'cut_replay') if k in scan and (
        any(v['status']!='below_trigger' for v in scan.get('replay',[])) if k=='reference'
        else scan[k]['status'] in ('unverified','review'))]
    if any(hard.values()) or old_pending or (
            audit['count']>1 and (not scan['comparable'] or not light['paired'])) or audit['features']['interior_cuts']:
        summary['status'] = 'hold_surface'
    summary.update(boundaries=hard, prior_unresolved=old_pending)
    owners = audit['ownership']
    tasks = {}
    def add(kind, example, keys):
        parts = sorted({owners[k]['region'] for k in keys if k in owners}) or ['unassigned']
        for part in parts:
            local = tasks.setdefault(part,{})
            if kind not in local:
                local[kind] = example
    for r in sorted(cuts, key=lambda c:(not c['priority'],-c['samples'])):
        add('cut', {k:r[k] for k in ('parts','kind','point','normal','across','samples','oblique_stations')},r['parts'])
    for field in ('interruptions','jumps'):
        for r in light[field]:
            add(field,r,r.get('parts',[r['part']]))
    for r in scan['risks']:
        add('turn',r,[r['part']])
    for r in result['first']['surface']:
        add(r['kind'],r,r['owners'])
    for row in result['lines']:
        if row['kind']=='unresolved':
            add('recheck',row,row['owners'])
    result['decision'] = dict(summary=summary, surface_first=tasks, form_after_surface=result['first']['form'],
                              folds=list(scan['folds']), view_frames=result['views'],
                              direction_losses=audit['direction_losses'], flags=audit['flags'])
    return result['decision']
