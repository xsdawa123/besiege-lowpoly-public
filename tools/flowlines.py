# Besiege LowPoly | Copyright (c) 2026 xsd
"""Find persistent creases on exposed 73 grid lines without named joints or cameras."""
import numpy as np
from shading import inspect_boundaries
import seam_profiles
from hybridfit.ray import engine, cast


def length(x):
    return np.linalg.norm(x,axis=-1)


def unit(x):
    return x / np.maximum(length(x)[...,None],1.e-30)


def lines(mesh, grid):
    w,h = grid
    if len(mesh.vertices) != 2*(w+1)*(h+1):
        # A collapsed triangle can be reconstructed as a 6-vertex prism.
        # No rectangular grid survives. Retain it in the ray scene and coverage.
        return
    sheets = np.asarray(mesh.vertices).reshape(2,h+1,w+1,3)
    for side,sheet in enumerate(sheets):
        up = sheet - sheets[1-side]
        for axis in range(2):
            rows = np.swapaxes(sheet,0,axis)
            thick = np.swapaxes(up,0,axis)
            for i,row in enumerate(rows):
                edge = (i==0 or i==len(rows)-1)
                tangent = np.diff(row,axis=0)
                cross = (rows[min(i+1,len(rows)-1)]-rows[max(i-1,0)])/(1 if edge else 2)
                cross = (cross[:-1]+cross[1:])*.5
                normal = unit(np.cross(tangent,cross))
                outward = thick[i,1:]+thick[i,:-1]
                normal *= np.sign((outward*normal).sum(1))[:,None]
                across = unit(np.cross(normal,tangent))
                width = np.abs((across*cross).sum(1))
                # Local footprint, including short grid lines on small attachments.
                radius = np.minimum(width*.37,length(tangent)*.32)
                valid = (radius>0)&(length(normal)>.9)
                if not valid.any():
                    continue
                segment = np.where(valid)[0].repeat(3)
                pos = row[segment]+tangent[segment]*np.tile([.2,.5,.8],valid.sum())[:,None]
                yield (side,axis,i,edge), (pos,normal[segment],across[segment],radius[segment],length(tangent[segment])/3,segment)


def orientation(mesh, grid):
    # Check handedness of both triangles per quad against the local thickness.
    # A nonzero total volume does not exclude a reversed tip.
    w,h=grid
    if len(mesh.vertices)!=2*(h+1)*(w+1):
        return None
    top,bottom=np.asarray(mesh.vertices).reshape(2,h+1,w+1,3)
    def triangles(s):
        a,b,c,d=s[:-1,:-1],s[:-1,1:],s[1:,:-1],s[1:,1:]
        return np.stack([[a,c,b],[b,c,d]]).transpose(2,3,0,1,4)
    delta=triangles(top-bottom)
    bad=[]
    for s in (top,bottom):
        corners=triangles(s)
        normal=np.cross(corners[...,1,:]-corners[...,0,:],corners[...,2,:]-corners[...,0,:])
        sign=(unit(normal)[...,None,:]*unit(delta)).sum(-1)
        bad.append(np.any(sign < -1.e-5,axis=-1))
    flip=np.logical_or(*bad)
    if not flip.any():
        return None
    j,i,k=np.argwhere(flip)[0]
    return dict(count=int(flip.sum()),point=triangles((top+bottom)/2)[j,i,k].mean(0))


def screen(source, candidate, geo, records):
    """Three points per segment, two baselines, both sides. Unseen is not a pass."""
    paths, chunks = [], []
    offset = 0
    coverage = {k:dict(tested=0,comparable=0) for k in geo}
    folds={}
    for key,m in geo.items():
        fold=orientation(m,records[key]['grid'])
        if fold:
            folds[key]=fold
        for (side,axis,index,edge),chunk in lines(m,records[key]['grid']):
            end = offset+len(chunk[0])
            paths.append((key,side,axis,index,edge,offset,end))
            chunks.append(chunk)
            offset=end
    if not paths:
        return dict(tested=0, visible=0, comparable=0, coverage=coverage, folds=folds, risks=[],
                    cuts=seam_profiles.scan(source,candidate,geo,records,[],()),
                    shading=dict(tested=0,paired=0,p95_deg=None,jumps=[],interruptions=[]))
    pos,normal,across,radius,weight,segment = (np.concatenate(c) for c in zip(*chunks))
    size = max(source.scale,candidate.scale)
    offsets = np.array([-1.,-.5,0.,.5,1.])
    start = pos[:,None,:]+(across*radius[:,None])[:,None,:]*offsets[None,:,None]
    origins = (start+normal[:,None,:]*size*1.5).reshape(-1,3)
    direction = np.repeat(-normal,len(offsets),axis=0)
    profiles = []
    for mesh in (source,candidate):
        tree=engine(mesh)
        hits=np.vstack([cast(tree,o,d) for o,d in zip(np.array_split(origins,1+len(origins)//50000),
                                                      np.array_split(direction,1+len(origins)//50000))])
        profiles.append(((hits.reshape(start.shape)-start)*normal[:,None,:]).sum(2))
    src,dst=profiles
    visible = np.isfinite(dst[:,2]) & (abs(dst[:,2]) < .13*radius+size*1.e-6)
    # Do not pair different depth layers, silhouette exits, or deep openings.
    def local(d):
        return np.isfinite(d).all(1) & (np.max(abs(np.diff(d,axis=1)),axis=1)<radius*.85)
    valid = visible & local(src) & local(dst) & (abs(src[:,2]) < 3*radius)
    def angles(d):
        slope = np.rad2deg(np.arctan2(d[:,[0,1,3,4]]-d[:,2,None],radius[:,None]*[1,.5,.5,1]))
        return np.abs(slope[:,:2]+slope[:,3:1:-1])
    ref,actual=angles(src),angles(dst)
    extra=(actual-ref).min(axis=1)
    # Require a sustained excess at both scales. A single noisy vertex is insufficient.
    suspect = valid & (ref.max(1)<12.) & (extra>12.)
    smooth=visible & local(src) & (abs(src[:,2])<3*radius) & (ref.max(1)<12.)
    shading=inspect_boundaries(tree,candidate,geo,records,paths,
                               (pos,normal,across,radius,weight,segment),smooth,local(dst))
    cuts=seam_profiles.scan(source,candidate,geo,records,paths,(pos,normal,across,radius,weight,segment))
    warnings=[]
    for key,side,axis,index,edge,a,b in paths:
        counter=coverage[key]
        counter['tested']+=b-a
        counter['comparable']+=int(valid[a:b].sum())
        ids=np.flatnonzero(suspect[a:b])+a
        for run in np.split(ids,np.flatnonzero((np.diff(ids)>1)|(np.diff(segment[ids])>1))+1):
            if len(run)<3 or weight[run].sum()<.18*weight[a:b].sum():
                continue
            j=run[np.argmax(extra[run])]
            warnings.append(dict(part=key,side=side,axis=axis,index=index,boundary=edge,
                                 span=float(weight[run].sum()),samples=len(run),
                                 source_deg=ref[j],candidate_deg=actual[j],excess_deg=float(extra[j]),
                                 source_profile=src[j],candidate_profile=dst[j],
                                 point=pos[j],normal=normal[j],across=across[j],radius=float(radius[j])))
    warnings.sort(key=lambda r:-r['span']*r['excess_deg'])
    return dict(tested=len(pos),visible=int(visible.sum()),comparable=int(valid.sum()),
                coverage=coverage,folds=folds,risks=warnings,shading=shading,cuts=cuts)



def replay(previous, candidate):
    """Keep earlier probe frames, even when the new panels are renamed or merged."""
    risks=previous['risks']
    if not risks:
        return []
    p,n,u=[np.array([r[k] for r in risks],float) for k in ('point','normal','across')]
    radius=np.array([r['radius'] for r in risks])
    if (not np.all(np.isfinite(p)) or not np.all(np.isfinite(radius)) or
            not np.all(radius>0) or not np.allclose(length(n),1.) or
            not np.allclose(length(u),1.) or not np.allclose((n*u).sum(1),0.,atol=1.e-6)):
        raise ValueError('Invalid prior probe frame')
    start=p[:,None,:]+(u*radius[:,None])[:,None,:]*np.linspace(-1,1,5)[None,:,None]
    origins=(start+1.5*candidate.scale*n[:,None,:]).reshape(-1,3)
    hits=cast(engine(candidate),origins,np.repeat(-n,5,axis=0))
    profile=((hits.reshape(start.shape)-start)*n[:,None,:]).sum(2)
    rows=[]
    for i,(old,d) in enumerate(zip(risks,profile)):
        row=dict(prior_index=i,prior_part=old['part'],point=p[i],before=old['excess_deg'])
        rows.append(row)
        if (not np.isfinite(d).all() or abs(d[2])>3*radius[i] or
                np.max(abs(np.diff(d)))>.85*radius[i]):
            row['status']='unverified'
            continue
        slope=np.rad2deg(np.arctan2(d[[0,1,3,4]]-d[2],radius[i]*np.array([1,.5,.5,1])))
        ang=np.abs(slope[:2]+slope[3:1:-1])
        extra=float(np.min(ang-old['source_deg']))
        row.update(after=extra,profile=d,status='persistent' if extra>12 else 'below_trigger')
    return rows


if __name__=='__main__':
    import argparse
    from pathlib import Path
    import trimesh as tr
    from hybridfit.codec import dump,load
    from residual import readback
    from parts import digest
    from optics import raw_mesh

    parser=argparse.ArgumentParser(description='Inspect a legacy 73 readback in original mesh coordinates')
    for key in ('project','candidate','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--reference',type=Path)
    args=parser.parse_args()
    if args.output.exists():
        parser.error('Keep prior measurements. Choose a fresh output path.')
    original=raw_mesh(args.project)
    meshes,names=readback(args.candidate)
    dst=tr.util.concatenate(meshes)
    data=load(args.candidate/'skins.json')
    result=screen(original,dst,dict(zip(names,meshes)),data['records'])
    result['geometry_hash']=digest(args.project/'input/mesh.npz')
    result['input_hashes']=[digest(args.candidate/n) for n in ('skins.json','skins.blocks.xml')]
    if args.reference:
        prior=load(args.reference)
        if prior.get('geometry_hash')!=result['geometry_hash']:
            parser.error('Prior scan used different source geometry')
        result['replay']=replay(prior,dst)
        result['cut_replay']=seam_profiles.replay_profiles(prior,dst)
        result['reference']=digest(args.reference)
    dump(args.output,result)
    print('comparable',result['comparable'],'risks',len(result['risks']),'orientation',len(result['folds']))
    light=result['shading']
    print('cross-sheet pairs',light['paired'],'jumps',len(light['jumps']),'interruptions',len(light['interruptions']))
    print('cut profiles',seam_profiles.summary(result['cuts']))
    if (result['cuts']['runs'] or result.get('cut_replay',{}).get('status') in ('review','unverified') or
            light['jumps'] or light['interruptions'] or result['risks'] or result['folds'] or not result['comparable'] or
            any(v['status']!='below_trigger' for v in result.get('replay',[]))):
        raise SystemExit(2)
