# Besiege LowPoly | Copyright (c) 2026 xsd
"""Matched mask normals and interior relief evidence from original and readback."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree


def first_hit(mesh, tree, origins, rays, shape):
    """Keep one depth and original face index per ray. Background stays NaN."""
    idx = tree.intersects_first(origins, rays)
    depth = np.full(len(idx), np.nan)
    for i in range(0,len(idx),50000):
        ids = np.flatnonzero(idx[i:i+50000]>=0)+i
        tri = mesh.vertices[mesh.faces[idx[ids]]]
        n = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        den = (n*rays[ids]).sum(1)
        num = (n*(tri[:,0]-origins[ids])).sum(1)
        depth[ids] = np.divide(num,den,out=np.full_like(num,np.nan),where=den!=0)
    return depth.reshape(shape), idx.reshape(shape)


def border_pairs(ref, trial, limit):
    """Pair nearby, similarly oriented external mask boundaries in pixel space."""
    def extract(mask):
        points = np.argwhere(mask & ~ndi.binary_erosion(mask))
        smooth = ndi.gaussian_filter(mask.astype(float),1.4)
        n = -np.stack(np.gradient(smooth),axis=-1)[tuple(points.T)]
        n /= np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1.e-9)
        return points,n
    a,na = extract(ref)
    b,nb = extract(trial)
    if not len(a) or not len(b):
        return b[:0],nb[:0],np.zeros(0)
    dist,ids = cKDTree(a).query(b)
    ok = (dist<=limit) & ((na[ids]*nb).sum(1)>.65)
    return b[ok],nb[ok],((a[ids]-b)*nb).sum(1)[ok]


def relief_lines(depth, step):
    """Find persistent interior ridges without treating background as a recess."""
    if not np.isfinite(step) or step<=0:
        raise ValueError('Expected a positive pixel spacing')
    valid = np.isfinite(depth)
    values = np.where(valid,depth/step,0.)
    line = np.zeros_like(valid)
    for axis in (0,1):
        votes = np.zeros(depth.shape,np.uint8)
        for width in (2,4,7):
            near = values-np.roll(values,width,axis)
            far = np.roll(values,-width,axis)-values
            turn = np.abs(np.arctan(near/width)-np.arctan(far/width))
            votes += turn>np.deg2rad(20)
        line |= votes>=2
    return line & ndi.binary_erosion(valid,iterations=7)


def relief_report(ref, trial, step, tolerance=2):
    if ref.shape!=trial.shape or ref.ndim!=2 or tolerance<0:
        raise ValueError('Need aligned depth grids and a nonnegative tolerance')
    a,b = (relief_lines(d,step) for d in (ref,trial))
    common = ndi.binary_erosion(np.isfinite(ref)&np.isfinite(trial),iterations=7)
    def away(src,dst):
        return src & common & (~dst if tolerance==0 else ~ndi.binary_dilation(dst,iterations=tolerance))
    missed,extra = away(a,b),away(b,a)
    def count(mask):
        return int(mask.sum())
    return dict(common=count(common),reference=count(a&common),candidate=count(b&common),
                missed=count(missed),extra=count(extra),unpaired=count(a&~common)),missed,extra


def interior_cuts(ref, trial, step, span):
    """Look for a deep or missing center between nearby flanks on a continuous source.

    Sample both image axes. All intervening source samples must be valid and
    locally continuous. Does not rely on candidate ownership or a surviving rim.
    """
    if ref.shape!=trial.shape or ref.ndim!=2 or not np.isfinite([step,span]).all() or min(step,span)<=0:
        raise ValueError('Expected aligned depths and positive lengths')
    ref_valid = np.isfinite(ref)
    diff = trial-ref
    threshold = max(.006*span,2*step)
    missing = ~np.isfinite(trial)
    center = ref_valid & (missing | (diff>threshold))
    output = np.zeros_like(center)
    for axis in (0,1):
        for r in sorted({2,4,max(5,int(round(span*.018/step)))}):
            if 2*r>=ref.shape[axis]:
                continue
            width = 2*r+1
            window = ndi.minimum_filter1d(ref_valid,width,axis=axis,mode='constant',cval=0)
            increments = np.abs(ref-np.roll(ref,1,axis))
            window &= ndi.maximum_filter1d(np.nan_to_num(increments,nan=np.inf),2*r,axis=axis,
                                            origin=-1,mode='constant',cval=np.inf)<1.6*step
            a,b = np.roll(diff,r,axis),np.roll(diff,-r,axis)
            # Reject tilted but continuous planes and genuine openings.
            sag = ref-(np.roll(ref,r,axis)+np.roll(ref,-r,axis))*.5
            output |= (window & center & (abs(sag)<step*.65) & (abs(a)<threshold*.6) &
                       (abs(b)<threshold*.6) & (missing | (diff-(a+b)*.5>threshold)))
    return output


def clusters(mask, grid, eye, ref, trial, faces=None, ownership=None):
    labels,n = ndi.label(mask,structure=np.ones((3,3),int))
    findings = []
    for i,sl in enumerate(ndi.find_objects(labels),1):
        y,x = np.nonzero(labels[sl]==i)
        y,x = y+sl[0].start,x+sl[1].start
        drop = trial[y,x]-ref[y,x]
        j = np.argmax(np.where(np.isfinite(drop),drop,np.inf))
        row = dict(samples=len(x),point=(grid[y[j],x[j]]-eye*ref[y[j],x[j]]).tolist(),
                   pixel=[int(x[j]),int(y[j])],misses=int((~np.isfinite(drop)).sum()),
                   depth=float(drop[j]) if np.isfinite(drop[j]) else None)
        if ownership is not None:
            src_ids,src_names,dst_ids,dst_names = ownership
            f,g = [arr[y[j],x[j]] for arr in faces]
            row.update(source=src_names[src_ids[f]],first=dst_names[dst_ids[g]] if g>=0 else None)
        findings.append(row)
    return sorted(findings,key=lambda row:-row['samples'])


def evidence(ref, trial, grid, eye, step, span, faces, ownership):
    report,missed,extra = relief_report(ref,trial,step)
    cuts = interior_cuts(ref,trial,step,span)
    report['cuts'] = clusters(cuts,grid,eye,ref,trial,faces,ownership)
    report['missing_ridges'] = [c for c in clusters(missed,grid,eye,ref,trial,faces,ownership)
                                if c['samples']>=4]
    report['extra_ridges'] = [c for c in clusters(extra,grid,eye,ref,trial,faces,ownership)
                              if c['samples']>=4]
    return report


def displacement_samples(source, parts, eyes, pixels, limit=10):
    """Observation rows: candidate point, screen normal, signed correction,
    part index, view index and pixel displacement. No control-point edits.
    """
    import trimesh as tr
    from optics import project
    from hybridfit.ray import engine
    if pixels<96 or not parts or not len(eyes) or limit<=0:
        raise ValueError('Invalid sampling parameters')
    candidate = tr.util.concatenate(list(parts.values()))
    who = np.repeat(np.arange(len(parts)),[len(m.faces) for m in parts.values()])
    bounds = np.array([np.minimum(source.bounds[0],candidate.bounds[0]),
                       np.maximum(source.bounds[1],candidate.bounds[1])])
    distance = np.linalg.norm(bounds[1]-bounds[0])*2
    source_tree,trial_tree = engine(source),engine(candidate)
    rows = []
    for view,eye in enumerate(eyes):
        origins,rays,shape = project(bounds,eye,pixels,distance)
        ref = (source_tree.intersects_first(origins,rays)>=0).reshape(shape)
        depth,faces = first_hit(candidate,trial_tree,origins,rays,shape)
        points,n,change = border_pairs(ref,np.isfinite(depth),limit)
        if len(points)==0:
            continue
        idx = tuple(points.T)
        ids = np.ravel_multi_index(idx,shape)
        steps = np.stack([origins[shape[1]]-origins[0],origins[1]-origins[0]])
        step = np.linalg.norm(steps[0])
        xyz = origins[ids]+depth[idx][:,None]*rays[ids]
        rows.append(np.column_stack([xyz,n@steps/step,change*step,who[faces[idx]],
                                     np.full(len(ids),view),change]))
    if not rows:
        raise ValueError('No mutually visible outline. Isolate the assembly or revise alignment.')
    return np.vstack(rows)



def suggest_patch(rows, vertices, grid, regularization=.02):
    """Return first-order corner and edge-midpoint shifts in source units.

    One unrotated readback frame, one quadrilateral, one observation set.
    Approximate the motion of both skins by their shared Coons basis. This
    deliberately leaves thickness, symmetry, adoption and validation to the caller.
    """
    w,h = grid
    rows,vertices = np.asarray(rows,float),np.asarray(vertices,float)
    if (w<1 or h<1 or vertices.shape!=(2*(w+1)*(h+1),3)
            or rows.ndim!=2 or rows.shape[1]!=10 or not np.isfinite(rows).all()
            or not np.isfinite(vertices).all() or not np.isfinite(regularization)
            or regularization<=0 or len(np.unique(rows[:,7]))!=1):
        raise ValueError('Expected one patch with two matching grids and finite evidence')
    if len(rows)<24 or len(np.unique(rows[:,8]))<3 or np.linalg.matrix_rank(rows[:,3:6])<2:
        raise ValueError('Insufficient independent directions')
    u,v = np.meshgrid(np.linspace(0,1,w+1),np.linspace(0,1,h+1))
    u,v = u.ravel(),v.ravel()
    corners = np.column_stack([(1-u)*(1-v),u*(1-v),u*v,(1-u)*v])
    mids = 4*np.column_stack([u*(1-u)*(1-v),v*(1-v)*u,u*(1-u)*v,v*(1-v)*(1-u)])
    coupling = .5*(np.eye(4)+np.roll(np.eye(4),-1,axis=0))
    basis = np.tile(np.column_stack([corners-mids@coupling,mids]),(2,1))
    span = np.linalg.norm(np.ptp(vertices,axis=0))
    if span<=0:
        raise ValueError('Degenerate patch')
    dist,ids = cKDTree(vertices).query(rows[:,:3],k=5)
    weights = np.maximum(dist/span,1.e-6)**-2
    B = (basis[ids]*(weights/weights.sum(1,keepdims=True))[:,:,None]).sum(1)
    design = (B[:,:,None]*rows[:,None,3:6]).reshape(len(rows),24)
    target = rows[:,6]/span
    tied = np.column_stack([-coupling,np.eye(4)])
    penalty = np.kron(np.eye(8)+.3*tied.T@tied,np.eye(3))
    weight = np.minimum(1.,3./np.maximum(abs(rows[:,9]),.1))
    for _ in range(3):
        m = design.T*weight
        change = np.linalg.solve(m@design+len(rows)*regularization*penalty,m@target)
        residual = np.abs(design@change-target)
        robust = max(1.e-7,1.5*np.median(residual))
        weight = np.minimum(1.,robust/np.maximum(residual,1.e-8))
    return change.reshape(8,3)*span


if __name__=='__main__':
    from pathlib import Path
    import argparse
    import trimesh as tr
    from autoview import frame,sphere
    from contour_guard import axis_fan
    from paired_views import region_keys
    from parts import digest
    from residual import readback
    from visual import inventory
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('root','protocol','model','output'):
        cli.add_argument(arg,type=Path)
    cli.add_argument('--region',default='all')
    cli.add_argument('--pixels',type=int,default=652)
    cli.add_argument('--seed',default='fit')
    args = cli.parse_args()
    if args.output.suffix!='.npz' or args.output.exists():
        cli.error('Use a fresh .npz file')
    paths = [args.root/'input/mesh.npz',args.protocol,args.protocol.with_name('plan.json'),
             args.model/'skins.json',args.model/'skins.blocks.xml']
    hashes = [digest(p) for p in paths]
    cfg,rows,ids = inventory(args.root,args.protocol)
    regions = {r['name']:r for r in cfg['regions']}
    regions['all'] = None
    if args.region not in regions:
        cli.error('Unknown region')
    region = regions[args.region]
    mask = (np.isin(ids,[i for i,row in enumerate(rows) if row['name'] in region['sources']])
            if region else np.ones(len(ids),bool))
    raw = np.load(paths[0])
    mesh = tr.Trimesh(raw['v'],raw['f'][mask],process=False)
    mesh.remove_unreferenced_vertices()
    meshes,names = readback(args.model)
    geo = dict(zip(names,meshes,strict=True))
    include = region_keys(geo,region)
    parts = {k:v for k,v in geo.items() if k in include}
    axes,_ = frame(mesh.triangles)
    eyes = np.vstack((axes,sphere(30,args.seed)@axes,axis_fan(axes,args.seed,5)))
    data = displacement_samples(mesh,parts,eyes,args.pixels)
    if hashes!=[digest(p) for p in paths]:
        raise ValueError('Geometry changed during measurement')
    np.savez_compressed(args.output,data=data,names=list(parts),eyes=eyes,hashes=hashes,
                        seed=args.seed,region=args.region,pixels=args.pixels)
    print('Observations',len(data),'paired views',len(np.unique(data[:,8])),'of',len(eyes))
