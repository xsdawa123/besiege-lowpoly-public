# Besiege LowPoly | Copyright (c) 2026 xsd
"""Exterior rail and tangent trials. Caller assigns admissible structural neighbours."""
from dataclasses import replace
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsmr
from skin_network import basis
from rail_fit import outline, sample_line, rim_frame, unit, length, matches, facing
from hybridfit.ray import engine,cast
from hybridfit.codec import checked,sample
from flowlines import orientation


def propose(src, assembly, specs, scale, islands, allowed, locked=(), *,
            search=.005, travel=.0025, blend=1., tangent=1., seat=.12):
    """Fit rail contact and a common tangent only where source sections support it.
    Meshes in original units. Source offsets and travel are fractions of source diagonal.
    """
    if (not 0<travel<search<.05 or not 0<blend<=1 or not 0<=tangent<=5 or
            not 0<=seat<=1 or not np.isfinite(scale) or scale<=0 or not set(locked)<=set(islands)):
        raise ValueError('Invalid fit parameters')
    accepted={frozenset(p) for p in allowed}
    if any(len(p)!=2 or not p<=set(islands) for p in accepted):
        raise ValueError('Explicit adjacency pairs required')
    surfaces={k:checked(specs[k])for k in islands}
    if not all(s.quad for s in surfaces.values()):
        raise ValueError('Quadrilateral skins required')
    size=src.scale*scale
    pairs=[p for p in matches(surfaces,islands,size*search)
           if frozenset((p[0],p[2])) in accepted and islands[p[0]]==islands[p[2]]
           and (p[0] not in locked or p[2] not in locked)]
    signs=facing(surfaces,pairs,assembly.copy().apply_scale(scale))
    tree=engine(src)
    free=sorted({k for a,i,b,j,d in pairs for k in (a,b)}-set(locked))
    if not free:return dict(specs),[]
    offset={k:24*i for i,k in enumerate(free)}
    rr=[];cc=[];vv=[];y=[]
    def eq(terms,n,b,w):
        for k,row in terms:
            if k not in offset:continue
            coeff=(row[:,None]*n[None,:]).ravel()
            idx=np.flatnonzero(coeff)
            rr.extend([len(y)]*len(idx));cc.extend(idx+offset[k]);vv.extend(w*coeff[idx])
        y.append(w*b)
    def side(k,i,t,n):
        s=surfaces[k]
        rim,band=outline(s,i)
        pick=0 if np.mean((sample_line(rim[0]-rim[1],t)*n).sum(1))>0 else 1
        p=sample_line(rim[pick],t)
        b=sample_line(band[pick],t)
        B=basis(s.width,s.height).reshape(s.height+1,s.width+1,8)
        u,v=np.rot90(B,i)[:2]
        return p,b,sample_line(u,t),sample_line(v,t)
    log=[]
    for (k,i,l,j,order),sign in zip(pairs,signs):
        if not sign:continue
        t=np.linspace(.04,.96,13)
        p,u,r=rim_frame(surfaces[k],i,t)
        q,v,s=rim_frame(surfaces[l],j,t[::order])
        if np.median((u*v).sum(1))>-.35:continue
        across=unit(u-v)
        n=sign*unit(np.cross(np.gradient(p+q,axis=0),across))
        a,b,A,B=side(k,i,t,n)
        c,d,C,D=side(l,j,t[::order],n)
        # Probe the original across both flanks at two scales. Preserve real hard lines.
        gap=np.minimum(length(b-a),length(d-c))
        radius=np.clip(.65*gap,size*.001,size*.008)
        mid=.5*(a+c)
        origins=mid[:,None,:]+(across*radius[:,None])[:,None,:]*np.linspace(-1,1,5)[None,:,None]
        rays=np.repeat(n,5,axis=0)
        hits=cast(tree,origins.reshape(-1,3)/scale+rays*(1.5*src.scale),-rays)
        heights=((hits.reshape(origins.shape)*scale-origins)*n[:,None,:]).sum(2)
        slopes=np.diff(heights,axis=1)*2/radius[:,None]
        smooth=(np.isfinite(slopes).all(1)&(np.max(abs(heights),axis=1)<radius*2)
                &(np.ptp(np.arctan(slopes),axis=1)<np.deg2rad(10)))
        if smooth.sum()<4:continue
        log.append(dict(owners=[k,l],edges=[i,j],smooth=int(smooth.sum())))
        for z in np.flatnonzero(smooth):
            normal=unit(n[z]-np.median(slopes[z])*across[z])
            delta=c[z]-a[z]
            contact=[(k,A[z]),(l,-C[z])]
            eq(contact,normal,delta@normal,2.2)
            overlap=.07*min(length(r[z]),length(s[z]))
            eq(contact,across[z],max(0.,delta@across[z]+overlap),1.2)
            # Drive the discrete flanks toward the measured source plane.
            for key,aa,bb,pa,pb in [(k,A,B,a,b),(l,C,D,c,d)]:
                eq([(key,aa[z]-bb[z])],normal,(pb[z]-pa[z])@normal,tangent)
                eq([(key,aa[z])],normal,(mid[z]+n[z]*heights[z,2]-pa[z])@normal,seat)
    if not log:return dict(specs),[]
    for k in free:
        for i,e in enumerate(surfaces[k].edges):
            row=np.zeros(8);row[4+i]=1;row[i]=row[(i+1)%4]=-.5
            for direction in np.eye(3):
                eq([(k,row)],direction,0,80 if e.straight else .34)
                eq([(k,np.eye(8)[i])],direction,0,1.75)
    mat=coo_matrix((vv,(rr,cc)),shape=(len(y),24*len(free))).tocsr()
    motion=lsmr(mat,y,damp=.3,atol=1.e-8,btol=1.e-8)[0].reshape(-1,8,3)
    moved=dict(specs)
    for k,x in zip(free,motion):
        if length(x).max()<1.e-8:continue
        x*=blend*min(1.,size*travel/length(x).max())
        original=specs[k]
        for i,e in enumerate(surfaces[k].edges):
            if e.straight:x[4+i]=.5*(x[i]+x[(i+1)%4])
        trial=replace(original,nodes=np.asarray(original.nodes)+x[:4],mids=np.asarray(original.mids)+x[4:])
        shape=checked(trial);mesh=sample(trial,scale)
        if mesh.volume<0:mesh.invert()
        if not mesh.is_volume or orientation(mesh,[shape.width,shape.height]):
            raise ValueError('Trial invalid. Backtrack whole group: '+k)
        moved[k]=trial
    return moved,log


def follow_segment(parent, edge, child, child_edge, interval, normal, max_move, overlap=.06):
    """Seat a short edge on a measured interval of an exposed rail, in machine space."""
    from rail_fit import deform
    if (not 0<=min(interval)<max(interval)<=1 or len(interval)!=2 or
            min(edge,child_edge)<0 or max(edge,child_edge)>3 or not 0<=overlap<=.5
            or not np.isfinite(max_move) or max_move<=0 or not np.isclose(length(np.asarray(normal)),1)):
        raise ValueError('Invalid partial edge mapping')
    a=checked(parent);b=checked(child)
    if not (a.quad and b.quad):raise ValueError('Quad edges required')
    t=np.linspace(0,1,3)
    p,u,r=rim_frame(a,edge,np.linspace(*interval,3))
    q,v,s=rim_frame(b,child_edge,t)
    if np.max((u*v).sum(1))>-.15 or min(abs(unit(r)@normal).min(),abs(unit(s)@normal).min())<.35:
        raise ValueError('Wrong side or non-opposing rails')
    motion=p+r*np.sign(r@normal)[:,None]-q-s*np.sign(s@normal)[:,None]
    motion+=v*(overlap*np.minimum(length(r),length(s)))[:,None]
    if length(motion).max()>max_move:raise ValueError('Outside travel')
    out=deform(child,{child_edge:motion})
    shape=checked(out)
    mesh=sample(out)
    if mesh.volume<0:mesh.invert()
    if not mesh.is_volume or orientation(mesh,[shape.width,shape.height]):
        raise ValueError('Invalid partial join')
    return out


def backtrack_group(reference, candidate, keys, scale):
    """Joint rollback for one incident patch group, including edits outside the solver."""
    keys=set(keys)
    if (not keys or not keys<=set(reference) or not keys<=set(candidate)
            or not np.isfinite(scale) or scale<=0):
        raise ValueError('Invalid rollback group')
    for key in keys:
        a,b=reference[key],candidate[key]
        if not (np.array_equal(a.scale,b.scale) and a.thickness==b.thickness and
                np.array_equal(a.rot,b.rot) and np.array_equal(a.pos,b.pos)
                and len(a.nodes)==len(b.nodes)==4):
            raise ValueError('Only control point edits with unchanged transforms')
    for strength in (1.,.8,.6,.4,.2,0.):
        trial=dict(candidate)
        for key in keys:
            a,b=reference[key],candidate[key]
            def mix(x,y):
                return np.asarray(x)*(1.-strength)+np.asarray(y)*strength
            sp=replace(b,nodes=mix(a.nodes,b.nodes),mids=mix(a.mids,b.mids))
            try:
                q=checked(sp)
                m=sample(sp,scale)
                if m.volume<0:m.invert()
                if not m.is_volume or orientation(m,[q.width,q.height]):
                    break
            except (AssertionError,ValueError):
                break
            trial[key]=sp
        else:
            return trial,strength
    raise ValueError('No valid control group. Rebuild this partition.')
