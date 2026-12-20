# Besiege LowPoly | Copyright (c) 2026 xsd
"""Constrained trial for AI-selected groups of thick quadrilateral sheets.
Only existing coincident controls in a declared rigid island share variables.
The trial does not replace thickness, contact, aperture or per-view acceptance.
"""
from dataclasses import replace
import numpy as np
import trimesh as tr
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import spsolve
from hybridfit.codec import checked, sample
from hybridfit.ray import engine
from profile_evidence import first_hit
from autoview import frame,sphere
from optics import project
from flowlines import orientation


def basis(w,h):
    u,v=np.meshgrid(np.linspace(0,1,w+1),np.linspace(0,1,h+1))
    u,v=u.ravel(),v.ravel()
    linear=np.stack([(1-u)*(1-v),u*(1-v),u*v,v*(1-u)],1)
    mid=4*np.stack([(1-u)*u*(1-v),u*(1-v)*v,u*(1-u)*v,(1-u)*(1-v)*v],1)
    return np.column_stack((linear-.5*(mid+np.roll(mid,1,axis=1)),mid))


def registry(specs, islands, locked):
    idx={}; mapping={}; fixed=set();tie=[];limits=[]
    for k,name in islands.items():
        sp=specs[k]
        if len(sp.nodes)!=4 or sp.mask or not name:
            raise ValueError('Use ordered quads in explicitly assigned islands')
        points=np.vstack([sp.nodes,sp.mids])
        corners=points[:4]
        lengths=np.linalg.norm(np.roll(corners,1,axis=0)-corners,axis=1)
        span=.12*lengths.min()
        ids=[]
        for j,p in enumerate(points):
            key=(name,tuple(p))
            if key not in idx:
                idx[key]=len(idx)
                limits.append(span)
            i=idx[key]
            limits[i]=min(limits[i],span)
            if k in locked:
                fixed.add(i)
            ids.append(i)
        mapping[k]=np.array(ids)
        for j,e in enumerate(checked(sp).edges):
            tie.append((ids[4+j],ids[j],ids[(j+1)%4],e.straight))
    return mapping,np.array(limits),fixed,tie


def observations(src,geo,seed,pixels,reach,*,ownership=None):
    # Both meshes stay in the rays. Reject a correspondence across different
    # functional leaves instead of pulling a buried wall towards its occluder.
    if ownership is not None:
        faces,nodes=ownership
        faces=np.asarray(faces)
        if faces.shape!=(len(src.faces),) or set(nodes)!=set(geo):
            raise ValueError('Require one owner per source triangle and skin')
        labels=np.asarray([nodes[k] for k in geo])
        if labels.ndim!=1 or not set(labels.tolist())<=set(faces.tolist()):
            raise ValueError('Unknown part in skin map')
    mesh=tr.util.concatenate(list(geo.values()))
    owners=np.repeat(np.arange(len(geo)),[len(m.faces)for m in geo.values()])
    offsets=np.cumsum([0]+[len(m.faces)for m in geo.values()])
    axes,_=frame(src.triangles)
    trees=engine(src),engine(mesh)
    count=np.zeros(len(geo),int)
    paired=[]
    for e in np.vstack([axes,-axes,sphere(14,seed)@axes]):
        o,d,_=project(src.bounds,e,pixels,2*max(src.scale,mesh.scale))
        a,i=first_hit(src,trees[0],o,d,(len(o),))
        b,j=first_hit(mesh,trees[1],o,d,(len(o),))
        all_faces=j
        ok=(i>=0)&(j>=0)&(abs(a-b)<reach)
        i,j=i[ok],j[ok]
        n,m=src.face_normals[i],mesh.face_normals[j]
        agree=abs((n*m).sum(1))
        incidence=n@e
        use=(agree>.78)&(abs(incidence)>.35)
        diff=(b[ok]-a[ok])*incidence
        w=agree**4*abs(incidence)/(1+(diff/(reach*.32))**2)
        ids=owners[j]
        if ownership is not None:
            use&=faces[i]==labels[ids]
        # Count every first-hit ray, even if it is too far from the reference to fit.
        count+=np.bincount(owners[all_faces[all_faces>=0]],minlength=len(count))
        paired.append(np.column_stack((ids,j-offsets[ids],n,diff,w))[use])
    return np.vstack(paired),dict(zip(geo,count.tolist()))


def border_pairs(a,b,shape,step,reach):
    """Match occupied-side silhouette pixels. Keep correct borders as zero displacement anchors."""
    from scipy.ndimage import binary_erosion, distance_transform_edt
    if not (np.isfinite([step,reach]).all() and min(step,reach)>0):
        raise ValueError('Positive scale and distance required')
    def outline(ids):
        mask=np.asarray(ids).reshape(shape)>=0
        return mask&~binary_erosion(mask,border_value=1)
    ref,cur=outline(a),outline(b)
    if not ref.any() or not cur.any():
        return np.empty(0,int),np.empty(0,int)
    dist,loc=distance_transform_edt(~ref,return_indices=True)
    take=np.where(cur&(dist*step<=reach))
    return np.ravel_multi_index(take,shape),np.ravel_multi_index(tuple(loc[:,take[0],take[1]]),shape)


def silhouette_samples(src,geo,seed,pixels,reach,*,ownership=None):
    """Optional image-plane constraints for the same graph as first-hit fitting.
    Never move a contour onto a neighbouring leaf. Use an independent view set for acceptance.
    """
    mesh=tr.util.concatenate(list(geo.values()))
    owners=np.repeat(np.arange(len(geo)),[len(m.faces) for m in geo.values()])
    offsets=np.cumsum([0]+[len(m.faces) for m in geo.values()])
    axes,_=frame(src.triangles)
    ta,tb=engine(src),engine(mesh)
    if ownership is not None:
        faces,nodes=ownership
        labels=np.asarray([nodes[k] for k in geo])
    blocks=[]
    # A contour may project from a side wall. Map that wall to its adjacent control vertices.
    for eye in np.vstack((axes,-axes,sphere(26,seed+'/training')@axes)):
        o,d,shape=project(src.bounds,eye,pixels,2*max(src.scale,mesh.scale))
        if min(shape)<2:continue
        i,j=ta.intersects_first(o,d),tb.intersects_first(o,d)
        u=o[1]-o[0];v=o[shape[1]]-o[0]
        step=np.linalg.norm(u)
        here,there=border_pairs(i,j,shape,step,reach)
        if not len(here):continue
        ids=owners[j[here]]
        if ownership is not None:
            keep=faces[i[there]]==labels[ids]
            here,there,ids=here[keep],there[keep],ids[keep]
        delta=o[there]-o[here]
        weights=1/(1+(np.linalg.norm(delta,axis=1)/(.55*reach))**2)
        for axis in (u/step,v/step):
            blocks.append(np.column_stack((ids,j[here]-offsets[ids],np.broadcast_to(axis,delta.shape),
                                           delta@axis,weights)))
    return np.vstack(blocks) if blocks else np.empty((0,7))


def fit(src,specs,geo,islands,locked,scale,seed='surface',pixels=212,limit=.004,reach=.015,coupling=8.,*,ownership=None,outline_weight=0.):
    """Geometry and observations in source units. Control displacements in machine units.
    limit and reach are fractions of the source bounding diagonal.
    """
    if (not np.isfinite(coupling) or coupling<0 or not 0<limit<reach<=.1 or not np.isfinite(scale) or scale<=0 or pixels<96
            or not islands or set(islands)-set(geo) or set(geo)!=set(specs)
            or set(locked)-set(islands)):
        raise ValueError('Invalid control group or trust radius')
    slots,caps,freeze,ties=registry(specs,islands,locked)
    values,visible=observations(src,geo,seed,pixels,reach*src.scale,ownership=ownership)
    if not np.isfinite(outline_weight) or outline_weight<0:
        raise ValueError('Invalid outline weighting')
    border=None
    if outline_weight:
        border=silhouette_samples(src,geo,seed,pixels,reach*src.scale,ownership=ownership)
    count=len(caps)
    bound=limit*src.scale*scale
    # Use assembled first hits. A buried part cannot borrow evidence from its neighbour.
    base=np.minimum(caps,bound)
    rhs=np.zeros(3*count)
    rows=[];cols=[];data=[]
    def add(ids,a):
        rows.extend(np.repeat(ids,len(ids)))
        cols.extend(np.tile(ids,len(ids)))
        data.extend(a.ravel())
    supports={}
    for i,(k,m) in enumerate(geo.items()):
        if k not in islands or k in locked:
            continue
        panel=checked(specs[k])
        hits=values[values[:,0]==i]
        hits=hits[hits[:,1]<4*panel.width*panel.height]
        supports[k]=len(hits)
        if border is not None:
            extra=border[border[:,0]==i].copy()
            extra[:,6]*=outline_weight
            hits=np.vstack([hits,extra])
        if len(hits)<16:
            continue
        # First-order patch displacement integrated at the rendered triangles.
        B=basis(panel.width,panel.height)
        a=B[m.faces[hits[:,1].astype(int)]%len(B)].mean(1)
        design=(a[:,:,None]*hits[:,None,2:5]).reshape(len(a),24)
        target=scale*hits[:,5]
        weight=hits[:,6]*min(1.,360/max(1,supports[k]))
        idx=(3*slots[k][:,None]+np.arange(3)).ravel()
        add(idx,(design.T*weight)@design)
        np.add.at(rhs,idx,(design.T*weight)@target)
    # Penalize changing the local bow. On an authored straight edge, lock the bow.
    for c,a,b,straight in ties:
        coeff=np.array([1.,-.5,-.5])
        add((3*np.array([c,a,b])[:,None]+np.arange(3)).ravel(),
            np.kron(np.outer(coeff,coeff),np.eye(3))*(1000 if straight else 4))
    # Nearby controls on the same rigid parent share a smooth displacement.
    # Apply coupling to *updates* only. Do not average away original creases.
    if coupling:
        from scipy.spatial import cKDTree
        groups={}
        for k,ix in slots.items():
            q=np.vstack([specs[k].nodes,specs[k].mids])
            groups.setdefault(islands[k],{}).update(zip(ix,q))
        radius=reach*src.scale*scale
        for group in groups.values():
            coords=np.array(list(group.values()))
            labels=list(group)
            pairs=cKDTree(coords).query_pairs(radius*2,output_type='ndarray')
            for i,j in pairs:
                relative=np.linalg.norm(coords[i]-coords[j])/radius
                weight=coupling/(.025+relative**2)
                add((np.array([labels[i],labels[j]])[:,None]*3+np.arange(3)).ravel(),
                    weight*np.kron([[1.,-1.],[-1.,1.]],np.eye(3)))
    system=coo_matrix((data,(rows,cols)),shape=(count*3,count*3)).tocsr()+eye(3*count)*2.1
    ids=np.repeat([i not in freeze for i in range(count)],3)
    step=np.zeros_like(rhs)
    if ids.any():
        step[ids]=spsolve(system[ids][:,ids],rhs[ids])
    step=step.reshape(-1,3)
    step*=np.minimum(1,base/np.maximum(1.e-15,np.linalg.norm(step,axis=1)))[:,None]
    for c,a,b,straight in ties:
        if straight and c not in freeze:
            step[c]=.5*(step[a]+step[b])
    # Backtrack all incident controls together. Do not tear a shared edge when one face folds.
    def trial(s):
        result={};rejected=set()
        for k,ix in slots.items():
            if k in locked or np.max(abs(s[ix]))<1.e-10:
                continue
            sp=specs[k]
            p=np.vstack((sp.nodes,sp.mids))+s[ix]
            fixed=replace(sp,nodes=p[:4],mids=p[4:])
            try:
                u=checked(fixed)
                g=sample(fixed,scale)
                if g.volume<0:g.invert()
                if not g.is_volume or orientation(g,[u.width,u.height]):
                    rejected.add(k);continue
            except (ValueError,AssertionError):
                rejected.add(k);continue
            result[k]=fixed
        return result,rejected
    # Lock the entire offending sheet including controls shared with neighbours.
    # Retry all sheets and reduce the step only if collateral damage propagates.
    initial=step.copy()
    for gain in (1.,.65,.36,.16,0.):
        step=initial.copy()
        frozen=set(freeze)
        rejected=set()
        for attempt in range(4):
            changed,bad=trial(gain*step)
            if not bad:break
            rejected.update(bad)
            for key in bad:frozen.update(slots[key])
            step[list(frozen)]=0.
            for c,a,b,straight in ties:
                if straight and c not in frozen:
                    step[c]=.5*(step[a]+step[b])
        if not bad and (changed or gain==0):
            return {**specs,**changed},dict(scale=scale,seed=seed,views=20,matched=len(values),
                contour_constraints=0 if border is None else len(border),
                first_hits=visible,support=supports,control_points=count,locked_points=len(frozen),rejected=sorted(rejected),
                shared_slots=len(slots)*8-count,changed=len(changed),gain=gain,
                peak=float(np.linalg.norm(step,axis=1).max()*gain/scale))



def seat_detail(spec, parent, direction, scale, offsets, reach, tree=None):
    """Seat a selected relief on its decoded, isolated support; keep the projected footprint.
    Offsets are desired signed heights for the four mid-surface corners in source units.
    Callers must identify the intended support, never fit against the whole assembly.
    """
    if not np.isfinite([scale,reach]).all() or min(scale,reach)<=0 or len(spec.nodes)!=4 or spec.mask:
        raise ValueError('Invalid seating geometry')
    d=np.asarray(direction,float)
    h=np.asarray(offsets,float)
    if (d.shape!=(3,) or not np.isfinite(d).all() or np.linalg.norm(d)<1.e-12 or
            h.shape!=(4,) or not np.isfinite(h).all() or max(abs(h))>reach):
        raise ValueError('Invalid direction or offset')
    d/=np.linalg.norm(d)
    p=np.vstack([spec.nodes,spec.mids])/scale
    distance=parent.scale+np.linalg.norm(parent.bounds.mean(0)-p.mean(0))+np.ptp(p,axis=0).max()
    z,f=first_hit(parent,tree if tree is not None else engine(parent),p+distance*d,
                  np.broadcast_to(-d,p.shape).copy(),(8,))
    if (not np.isfinite(z).all() or max(abs(distance-z))>reach or
            min(abs(parent.face_normals[f]@d))<.17):
        return None,'uncertain_support'
    correction=distance-z+np.r_[h,.5*(h+np.roll(h,-1))]
    if max(abs(correction))>reach:
        return None,'move_limit'
    q=(p+correction[:,None]*d)*scale
    trial=replace(spec,nodes=q[:4],mids=q[4:],pos=q[:4].mean(0))
    try:
        surface=checked(trial)
        m=sample(trial,scale)
        if m.volume<0:m.invert()
        if not m.is_volume or orientation(m,[surface.width,surface.height]):
            return None,'fold'
    except (ValueError,AssertionError):
        return None,'invalid'
    return trial,'trial'


def protect_opening(points, normals, allowed, baseline, trial, group, scale):
    """Backtrack a connected edit as a unit until all protected ray segments are clear.
    Both endpoints are checked. The caller supplies measured center points in source units.
    """
    p=np.asarray(points,float)
    normals=np.asarray(normals,float)
    if (p.ndim!=2 or p.shape[1]!=3 or normals.shape!=p.shape or not len(p)
            or not np.isfinite(p).all() or not np.isfinite(normals).all()
            or not np.allclose(np.linalg.norm(normals,axis=1),1) or not group
            or not np.isfinite([allowed,scale]).all() or min(allowed,scale)<=0):
        raise ValueError('Invalid opening probes')
    controls={}
    for key in group:
        a,b=baseline[key],trial[key]
        if (len(a.nodes)!=4 or len(b.nodes)!=4 or a.mask or b.mask or
                not np.allclose(a.rot,b.rot) or a.thickness!=b.thickness or a.version!=b.version):
            raise ValueError('Opening guard requires compatible quads')
        controls[key]=(a,b)
    log=[]
    for fraction in np.linspace(1,0,21):
        def mix(a,b):
            return (1-fraction)*np.asarray(a)+fraction*np.asarray(b)
        edited={}
        meshes=[]
        for key,(a,b) in controls.items():
            sp=replace(b,nodes=mix(a.nodes,b.nodes),mids=mix(a.mids,b.mids),
                       scale=mix(a.scale,b.scale),pos=mix(a.pos,b.pos))
            panel=checked(sp)
            m=sample(sp,scale)
            if m.volume<0:m.invert()
            if not m.is_volume or orientation(m,[panel.width,panel.height]):
                break
            meshes.append(m)
            edited[key]=sp
        if len(meshes)!=len(group):
            log.append(dict(fraction=fraction,invalid=True))
            continue
        combined=tr.util.concatenate(meshes)
        tree=engine(combined)
        hit=np.zeros(len(p),bool)
        # Short probes may lie entirely inside a solid. Check each volume
        # separately so overlapping solids cannot cancel by parity.
        for mesh in meshes:
            active=np.flatnonzero(~hit & ((p>=mesh.bounds[0]) & (p<=mesh.bounds[1])).all(axis=1))
            if len(active):
                hit[active]=engine(mesh).contains_points(p[active])
        for d in (normals,-normals):
            z,_=first_hit(combined,tree,p-allowed*d,d,(len(p),))
            hit|=z<=2*allowed
        log.append(dict(fraction=fraction,blocked=int(hit.sum())))
        if not hit.any():
            return {**trial,**edited},log
    return None,log


def wrap_edges(specs,geo,islands,locked,scale):
    """Compensate convex thickness offsets on explicitly shared edges only.
    Never bridge two unrelated boundaries or retreat an existing overlap.
    Re-audit other edges at changed corners in the full context.
    """
    from rail_fit import facing, rim_frame, unit, deform
    panels={k:checked(specs[k])for k in islands}
    edges={}
    for k,surface in panels.items():
        if not surface.quad or surface.spec.mask or not islands[k]:
            raise ValueError('Only certified quad islands')
        for i,e in enumerate(surface.edges):
            # Use the original double-precision controls, not recomputed endpoints.
            a,b=map(tuple,np.asarray(specs[k].nodes)[[i,(i+1)%4]])
            signature=(islands[k],tuple(sorted((a,b))),tuple(specs[k].mids[i]))
            edges.setdefault(signature,[]).append((k,i,a))
    pairs=[]
    for items in edges.values():
        if len(items)!=2:
            continue
        (k,i,x),(l,j,y)=items
        if k!=l and k not in locked and l not in locked:
            pairs.append((k,i,l,j,1 if x==y else -1))
    signs=facing(panels,pairs,tr.util.concatenate(list(geo.values())).apply_scale(scale))
    t=np.array([.03,.5,.97])
    moves={}
    eligible=[]
    for pair,side in zip(pairs,signs):
        if not side: continue
        k,i,l,j,order=pair
        a,u,r=rim_frame(panels[k],i,t)
        b,v,s=rim_frame(panels[l],j,t[::order])
        n=side*unit(np.cross(np.gradient(a+b,axis=0),u-v))
        if np.max((u*v).sum(1))>-.25: continue
        right=s*np.sign((s*n).sum(1))[:,None]
        left=r*np.sign((r*n).sum(1))[:,None]
        delta=b+right-a-left
        distance=(delta*(u-v)).sum(1)/np.maximum(((u-v)**2).sum(1),1.e-9)
        h=np.minimum(np.linalg.norm(left,axis=1),np.linalg.norm(right,axis=1))
        step=np.clip(distance+.06*h,0,.92*h)
        if step.max()<1.e-7: continue
        moves.setdefault(k,{})[i]=step[:,None]*u
        moves.setdefault(l,{})[j]=(step[:,None]*v)[::order]
        eligible.append(pair)
    for strength in (1.,.65,.3,0.):
        changed={}
        for key,offset in moves.items():
            try:
                trial=deform(specs[key],offset,strength)
                s=checked(trial)
                m=sample(trial,scale)
                if m.volume<0:m.invert()
                if not m.is_volume or orientation(m,[s.width,s.height]):
                    break
                changed[key]=trial
            except (ValueError,AssertionError):
                break
        else:
            return {**specs,**changed},dict(shared=len(pairs),pairs=eligible,strength=strength)
    raise ValueError('Review input grids')


def select_families(reports, families):
    """Propose an owner-family rollback from paired views, never auto-approve a mix.
    reports are (surface, flowlines) pairs for one source and identical view frames.
    Family membership is supplied explicitly, including confirmed repeated motifs.
    """
    from collections import Counter
    if not reports or not families:
        raise ValueError('Need comparable candidates and named groups')
    first=reports[0][0]
    results=[]
    for surface,flow in reports:
        if (surface['source']!=first['source'] or surface['views']!=first['views'] or
                surface['pixels']!=first['pixels'] or surface['model']!=flow['input_hashes'][2]
                or flow['geometry_hash']!=surface['source']):
            raise ValueError('Different source, model or camera set')
        scores={label:Counter() for label in set(families.values())}
        def score(keys,tag,number):
            for label in {families[k] for k in keys}:
                scores[label][tag]+=number
        for row in surface['lines']:
            if row['kind'] not in ('clear','unresolved'):
                score(row['owners'],row['kind'],row['samples'])
        for row in flow['cuts']['runs']:
            score(row['parts'],'cut',row['span'])
        for row in flow['shading']['jumps']:
            score(row['parts'],'jump',row['span']*row['mean_deg']/90)
        for row in flow['risks']:
            score([row['part']],'turn',row['span']*row['excess_deg']/90)
        for k in flow['folds']:
            score([k],'fold',1)
        for row in surface['landmarks']:
            if row['now']['state']!='matched':
                score([k for k in row['now']['owners'] if k is not None],'form',1)
        results.append(scores)
    choice={}
    for tag in results[0]:
        def priority(index):
            x=results[index][tag]
            return (x['fold'],x['through'],x['cut']+x['jump']+x['turn'],
                    x['step']+x['crease']+x['ridge_or_cut'],x['form'])
        choice[tag]=min(range(len(results)),key=priority)
    return choice,results


def coupled_rollback(current, fallback, families, reports, fallback_reports):
    """Restore whole families incident to leak observations, from one clean donor.
    A new candidate is always provisional. Decode and audit the whole assembly again.
    """
    if (set(current)!=set(fallback) or set(current)!=set(families)
            or not reports or len(reports)!=len(fallback_reports)):
        raise ValueError('Incompatible parts or reports')
    selected=set()
    for a,b in zip(reports,fallback_reports):
        select_families([a,b],families)
        for row in a[0]['lines']:
            if row['kind']=='through':
                if not row['owners']:
                    raise ValueError('Leak has no identified owners')
                selected.update(families[k] for k in row['owners'])
        if any(row['kind']=='through' for row in b[0]['lines']) or b[1]['folds']:
            raise ValueError('Donor has leak or fold')
    restored=[k for k,g in families.items() if g in selected]
    return {**current,**{k:fallback[k] for k in restored}},restored
