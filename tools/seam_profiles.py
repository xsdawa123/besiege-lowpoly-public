# Besiege LowPoly | Copyright (c) 2026 xsd
"""Find bounded cuts between first-hit surfaces. All lengths use source units."""
import numpy as np
from hybridfit.ray import engine

# Resolve a slit much narrower than a cell without depending on a raster pixel.
_POS = np.array([.003,.008,.018,.035,.06,.10,.15,.22,.30,.40,.52,.66,.82,1.])
# Never cast exactly down a coincident border. Roundoff can open a zero-width seam.
X = np.r_[-_POS[::-1],_POS]


def trace(tree, frames, distance, owners=None, tilt=0.):
    pos, normal, across, radius = frames
    along = np.cross(normal,across)
    eye = normal + tilt*along
    eye /= np.linalg.norm(eye,axis=1,keepdims=True)
    start = pos[:,None] + (across*radius[:,None])[:,None]*X[None,:,None]
    depth = np.full(start.shape[:2],np.nan)
    who = np.full(depth.shape,-1,int)
    for a in range(0,len(pos),1500):
        block = slice(a,a+1500)
        rays = np.repeat(eye[block],len(X),axis=0)
        targets = start[block].reshape(-1,3)
        points, ids, tri = tree.intersects_location(targets+distance*rays,-rays,multiple_hits=False)
        depth[block].flat[ids] = ((points-targets[ids])*np.repeat(normal[block],len(X),axis=0)[ids]).sum(1)
        if owners is not None:
            who[block].flat[ids] = owners[tri]
    return depth/radius[:,None],who


def relief(depth):
    # Signed deviation below the chord, independent of common offset and tilt.
    chord = (depth[:,0,None]*(1-X)+depth[:,-1,None]*(1+X))*.5
    return chord-depth


def continuous(src):
    return (np.isfinite(src).all(1) & (abs(src).max(1)<2.5) &
            (abs(relief(src)).max(1)<.15) & (abs(np.diff(src,axis=1)).max(1)<.28))


def classify(dst):
    # Demand visible shoulders near the original edge plane and an abrupt
    # drop AND return. An ordinary step or crease has no bounded, abrupt
    # excursion. Neither is proof of a hole.
    shoulders = (abs(dst[:,[0,-1]]).max(1)<.86)
    sag = np.where(np.isfinite(dst),relief(dst),np.inf)
    steep = np.diff(np.minimum(sag,3.),axis=1)
    cut = (sag>.32) & (abs(X)<.82)
    bounded = shoulders & cut.any(1) & (steep.max(1)>.20) & (steep.min(1)<-.20)
    return bounded,sag


def nearest_rim(mesh, grid, point, normal):
    """A local edge hypothesis, not an instruction to weld whole edges."""
    w,h = grid
    if len(mesh.vertices)!=2*(h+1)*(w+1):
        return None
    sheets = np.asarray(mesh.vertices).reshape(2,h+1,w+1,3)
    best = None
    for i,border in enumerate((sheets[:,0],sheets[:,:,-1],sheets[:,-1,::-1],sheets[:,::-1,0])):
        # Pick the rim facing the probe. Retain the same parameter at mid-thickness.
        for side in (0,1):
            rim = border[side]
            delta = np.diff(rim,axis=0)
            t = np.clip(((point-rim[:-1])*delta).sum(1)/np.maximum((delta*delta).sum(1),1.e-24),0.,1.)
            outer = rim[:-1]+t[:,None]*delta
            mid = border.mean(0)
            mid = mid[:-1]+t[:,None]*np.diff(mid,axis=0)
            dist = np.linalg.norm(outer-point,axis=1)
            dist[(outer-mid)@normal<0.] = np.inf
            j = np.argmin(dist)
            if np.isfinite(dist[j]) and (best is None or dist[j]<best['distance']):
                best = dict(edge=i,sign=1-2*side,segments=len(delta),distance=dist[j],
                            position=outer[j],mid=mid[j],fraction=(j+t[j])/len(delta))
    return best


def scan(source, candidate, geo, records, paths, frames):
    """Use the same boundary stations as flowlines, before smoothness filtering."""
    pos,normal,across,radius,weight,segment = frames
    names = list(geo)
    owners = np.repeat(np.arange(len(names)),[len(m.faces) for m in geo.values()])
    if len(owners)!=len(candidate.faces):
        raise ValueError('Expected concatenated readback in part order')
    paths_by_id, rows, parent = [], [], []
    for name,side,axis,index,edge,a,b in paths:
        if edge:
            parent.extend([names.index(name)]*(b-a))
            rows.extend(range(a,b))
            paths_by_id.extend([(name,side,axis,index)]*(b-a))
    result = dict(tested=len(rows), paired=0, comparable=0, excluded_source=0,
                  offsets=X, runs=[], isolated=0, stations=0, priority_pairs=0)
    if not rows:
        return result
    pos,normal,across,radius,weight,segment = frames
    ids = np.array(rows)
    size = max(source.scale,candidate.scale)
    r = np.clip(radius[ids]*2.,size*.0015,size*.012)
    base = (pos[ids],normal[ids],across[ids],r)
    dst_tree,src_tree = engine(candidate),engine(source)
    d,w = trace(dst_tree,base,1.5*size,owners)
    flanks = w[:,[0,-1]]
    pair = ((flanks>=0).all(1) & (flanks[:,0]!=flanks[:,1]) &
            (flanks==np.array(parent)[:,None]).any(1) & (abs(d[:,[0,-1]]).max(1)<.86))
    selected = np.flatnonzero(pair)
    result['paired'] = len(selected)
    if not len(selected):
        return result
    src,_ = trace(src_tree,tuple(v[selected] for v in base),1.5*size)
    ref = np.full_like(d,np.nan)
    ref[selected] = src
    smooth = continuous(ref)
    result['comparable'] = int(smooth.sum())
    bounded,sag = classify(d)
    result['excluded_source'] = int((pair & bounded & ~smooth).sum())
    found = np.flatnonzero(smooth & bounded)
    result['stations'] = len(found)
    if not len(found):
        return result
    votes = np.zeros(len(ids),int)
    view = tuple(v[found] for v in base)
    for tilt in (-.45,.45):
        dd,ww = trace(dst_tree,view,1.5*size,owners,tilt=tilt)
        sd,_ = trace(src_tree,view,1.5*size,tilt=tilt)
        votes[found] += continuous(sd) & classify(dd)[0] & (ww[:,[0,-1]]==flanks[found]).all(1)
    groups = []
    for j in found:
        if (not groups or j!=last+1 or paths_by_id[j]!=paths_by_id[last] or
                segment[ids[j]]>segment[ids[last]]+1 or not np.array_equal(flanks[j],flanks[last])):
            groups.append([])
        groups[-1].append(j)
        last = j
    for run in groups:
        if len(run)==1:
            result['isolated'] += 1
        # Retain each station to replay shortened cracks after renaming / merging.
        center = np.mean(run)
        j = max(run,key=lambda k:(votes[k],sag[k].max(),-abs(k-center)))
        a = ids[j]
        part,side,axis,index = paths_by_id[j]
        peak = np.argmax(sag[j])
        lo = hi = peak
        while lo>0 and sag[j,lo-1]>.32:
            lo -= 1
        while hi<len(X)-1 and sag[j,hi+1]>.32:
            hi += 1
        value = d[j,peak]
        deepest = w[j,peak]
        kind = ('miss' if deepest<0 else 'third_surface' if deepest not in flanks[j] else 'notch')
        result['runs'].append(dict(part=part,side=side,axis=axis,index=index,
            parts=[names[k] for k in flanks[j]], kind=kind,
            hit=names[deepest] if deepest>=0 else None,
            point=pos[a],normal=normal[a],across=across[a],radius=r[j],
            span=weight[ids[run]].sum(),samples=len(run),oblique_stations=int((votes[run]>0).sum()),
            drop=sag[j,peak]*r[j] if np.isfinite(value) else None,
            width_bounds=r[j]*np.array([X[hi]-X[lo],X[hi+1]-X[lo-1]]),
            reference=ref[j]*r[j],candidate=[v*r[j] if np.isfinite(v) else None for v in d[j]],
            frames=np.column_stack([v[run] for v in base])))
    for row in result['runs']:
        row['priority'] = (row['samples']>=3 and row['oblique_stations']>=2 and
                           row['width_bounds'][0]>size*1.e-5 and row['kind']!='notch')
        if row['priority']:
            rims = [nearest_rim(geo[k],records[k]['grid'],row['point'],row['normal']) for k in row['parts']]
            row['rims'] = rims
            if all(rims):
                row['mid_distance'] = np.linalg.norm(rims[0]['mid']-rims[1]['mid'])
                row['outer_distance'] = np.linalg.norm(rims[0]['position']-rims[1]['position'])
    result['runs'].sort(key=lambda v:(not v['priority'],v['samples']<2,not v['oblique_stations'],-v['span']))
    result['priority_pairs'] = len({tuple(sorted(v['parts'])) for v in result['runs'] if v['priority']})
    return result



def replay_profiles(prior, candidate):
    """Check all previous stations in source space, even if the boundary disappeared."""
    old = prior.get('cuts')
    if old is None:
        return dict(status='unverified', reason='legacy report without cut profiles', runs=[])
    if not np.array_equal(old['offsets'],X):
        raise ValueError('Re-scan old model with current profile spacing')
    runs = old['runs']
    if not runs:
        return dict(status='no_prior_runs',runs=[])
    table = np.concatenate([np.asarray(row['frames'],float) for row in runs])
    if table.ndim!=2 or table.shape[1]!=10 or not np.isfinite(table).all() or np.any(table[:,9]<=0):
        raise ValueError('Invalid cut profiles')
    base = (table[:,:3],table[:,3:6],table[:,6:9],table[:,9])
    if not (np.allclose(np.linalg.norm(base[1],axis=1),1.) and
            np.allclose(np.linalg.norm(base[2],axis=1),1.) and
            np.allclose((base[1]*base[2]).sum(1),0.,atol=1.e-6)):
        raise ValueError('Invalid cut frame')
    tree = engine(candidate)
    distance = 1.5*max(candidate.scale,np.linalg.norm(base[0]-candidate.bounds.mean(0),axis=1).max())
    d,_ = trace(tree,base,distance)
    persistent = classify(d)[0]
    # A moved or hidden flank cannot turn a gap into a verified improvement.
    valid = continuous(d) & (abs(d).max(1)<.86)
    rows = []
    start = 0
    for i,row in enumerate(runs):
        end = start+len(row['frames'])
        n = int(persistent[start:end].sum())
        u = int((~valid[start:end] & ~persistent[start:end]).sum())
        rows.append(dict(prior_index=i,persistent=n,unverified=u,
                         status='persistent' if n else 'unverified' if u else 'below_trigger'))
        start = end
    status = 'review' if any(row['status']!='below_trigger' for row in rows) else 'below_trigger'
    return dict(status=status,runs=rows)


def summary(cuts):
    return {k:v for k,v in cuts.items() if k not in ('runs','offsets')} | dict(runs=len(cuts['runs']))
