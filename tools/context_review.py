# Besiege LowPoly | Copyright (c) 2026 xsd
"""Early in-place visibility diagnostics. Never emit a model or change acceptance."""
import numpy as np
from scipy.ndimage import maximum_filter, label, find_objects
from PIL import Image
from parts import write
from local_review import scene, shoot, unit


def classify(a,b,step,tol):
    """Compare regular first hits, including returns from much deeper layers."""
    if step<=0 or tol<=0 or not np.isfinite([step,tol]).all():
        raise ValueError('Positive sampling pitch and tolerance required')
    va,vb=np.isfinite(a),np.isfinite(b)
    d=np.zeros_like(a,dtype=float)
    np.subtract(b,a,out=d,where=va&vb)
    def edges(z):
        jumps=np.zeros(z.shape,bool)
        for x in (0,1):
            t=z.T if x else z
            j=jumps.T if x else jumps
            f,g=t[:,:-1],t[:,1:]
            ok=np.isfinite(f)&np.isfinite(g)
            mask=(np.isfinite(f)!=np.isfinite(g))|(ok&(abs(np.subtract(f,g,out=np.zeros_like(f),where=ok))>max(tol,2*step)))
            j[:,1:]|=mask
            j[:,:-1]|=mask
        return jumps
    src,dst=edges(a),edges(b)
    # Localised return to neighbouring depth distinguishes a narrow trough
    # from a single silhouette or the ordinary wall of an opening.
    trough=np.zeros(a.shape,bool)
    for x in (0,1):
        q=d.T if x else d
        valid=(va&vb).T if x else va&vb
        leak=(va&~vb).T if x else va&~vb
        out=trough.T if x else trough
        for k in (1,2,3):
            r=q[:,k:-k]
            ends=valid[:,:-2*k]&valid[:,2*k:]
            out[:,k:-k]|=ends&(leak[:,k:-k]|(valid[:,k:-k]&(r>tol)&
                (r-np.maximum(q[:,:-2*k],q[:,2*k:])>max(tol,2*step))))
    return dict(missing=va&~vb,filled=~va&vb,deep=d>tol,proud=d< -tol,
                new_step=dst&~maximum_filter(src,size=3)&va,
                lost_step=src&~maximum_filter(dst,size=3)&vb,
                slit=trough&~maximum_filter(src,size=3)),d


def profile_bends(a,b,step,radii=(2,5),degrees=12.):
    """Compare signed cross-section turning and slope on continuous returns only.

    Distances use the same unit as the ray pitch. Both images must be registered.
    A jump in either image invalidates the entire stencil, even between endpoints.
    """
    a,b=np.asarray(a,float),np.asarray(b,float)
    if a.ndim!=2 or a.shape!=b.shape or not np.isfinite(step) or step<=0:
        raise ValueError("Need aligned depth images and positive pitch")
    limit=np.radians(degrees)
    if not 0<limit<np.pi/2 or not radii or any(not isinstance(k,int) or k<1 for k in radii):
        raise ValueError("Invalid profile scale or angle")
    score=np.zeros(a.shape)
    turn=np.zeros(a.shape)
    covered=np.zeros(a.shape,bool)
    for flip in (False,True):
        x,y=(a.T,b.T) if flip else (a,b)
        valid=np.isfinite(x)&np.isfinite(y)
        jump=~(valid[:,1:]&valid[:,:-1])
        for q in (x,y):
            diff=np.subtract(q[:,1:],q[:,:-1],out=np.zeros_like(q[:,1:]),where=~jump)
            jump|=abs(diff)>2*step
        edge=np.pad(np.cumsum(jump,axis=1),((0,0),(1,0)))
        for k in radii:
            if 2*k>=x.shape[1]:continue
            ok=edge[:,2*k:]==edge[:,:-2*k]
            def angles(t):
                m=t[:,k:-k]
                left=np.subtract(m,t[:,:-2*k],out=np.zeros_like(m),where=ok)
                right=np.subtract(t[:,2*k:],m,out=np.zeros_like(m),where=ok)
                u,v=np.arctan2(left,k*step),np.arctan2(right,k*step)
                return (u+v)*.5,v-u
            alpha,da=angles(x)
            beta,db=angles(y)
            sl=(slice(k,-k),slice(None)) if flip else (slice(None),slice(k,-k))
            def orient(t):return t.T if flip else t
            covered[sl]|=orient(ok)
            score[sl]=np.maximum(score[sl],orient(abs(alpha-beta)))
            turn[sl]=np.maximum(turn[sl],orient(abs(da-db)))
    return dict(slope=score>limit,bend=turn>limit),covered


def axes(tri):
    # Source area weighting avoids bias towards tessellated regions.
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    p=tri.reshape(-1,3)
    w=np.repeat(area,3)
    if not w.sum():raise ValueError('No source area')
    v=p-np.average(p,axis=0,weights=w)
    return np.linalg.eigh((v*w[:,None]).T@v)[1].T


def compare(ref,dst,origin,direction,shape,step,tol,source_names,skins):
    a,src=shoot(ref,origin,direction)
    b,own=shoot(dst,origin,direction)
    masks,d=classify(a.reshape(shape),b.reshape(shape),step,tol)
    profiles,_=profile_bends(a.reshape(shape),b.reshape(shape),step)
    masks.update(profiles)
    img=np.full((*shape,3),238,'uint8')
    img[(np.isfinite(a)|np.isfinite(b)).reshape(shape)]=[169,183,190]
    colors=[[189,42,97],[7,97,176],[239,154,60],[52,178,162],[136,39,174],[30,45,81],[235,27,27],[20,128,189],[215,97,38]]
    stats={};examples={}
    for (key,m),color in zip(masks.items(),colors):
        paint=m if key not in profiles else m&np.all(img==[169,183,190],axis=-1)
        img[paint]=color
        stats[key]=int(m.sum())
        if not stats[key]:continue
        cc,n=label(m,np.ones((3,3)))
        regions=find_objects(cc)
        counts=np.bincount(cc.ravel())
        samples=[]
        for idx in np.argsort(-counts[1:])[:6]+1:
            sl=regions[idx-1]
            ii,jj=np.where(cc[sl]==idx)
            ii+=sl[0].start;jj+=sl[1].start
            k=len(ii)//2 if key in profiles else np.argmax(abs(d[ii,jj]))
            i,j=ii[k],jj[k]
            flat=i*shape[1]+j
            zone=own.reshape(shape)[max(0,i-2):i+3,max(0,j-2):j+3]
            samples.append(dict(pixels=int(counts[idx]),row=int(i),col=int(j),
               reference=source_names[src[flat]] if src[flat]>=0 else None,
               hit=skins[own[flat]] if own[flat]>=0 else None,
               nearby=[skins[w] for w in np.unique(zone) if w>=0],
               point=(origin[flat]+direction*min(a[flat],b[flat])).tolist(),
               delta=float(d[i,j]) if np.isfinite(a[flat]) and np.isfinite(b[flat]) else None))
        examples[key]=samples
    return dict(counts=stats,witness=examples),img


def scan(tri,ids,names,geo,dest,pixels=512):
    if pixels<32:raise ValueError('Insufficient sampling')
    ref=scene(tri,ids)
    skins=list(geo)
    dst=scene(np.concatenate([geo[k].triangles for k in skins]),
              np.repeat(np.arange(len(skins)),[len(geo[k].faces) for k in skins]))
    a,b,c=axes(tri)
    p=tri.reshape(-1,3)
    span=np.linalg.norm(np.ptp(p,axis=0))
    bounds=np.vstack([ref[1],dst[1]])
    results=[]
    for v in (a,b,c,unit(a+b+c),unit(a+b-c)):
        for sign in (-1,1):
            eye=v*sign
            side=unit(np.cross(eye,min((a,b,c),key=lambda q:abs(q@eye))))
            up=np.cross(eye,side)
            xy=p@np.array([side,up]).T
            hi,lo=xy.max(0),xy.min(0)
            step=max(hi-lo)/(pixels-8)
            w,h=np.ceil((hi-lo)/step).astype(int)+8
            y,x=np.mgrid[:h,:w]
            center=(hi+lo)/2
            origin=(np.outer(center[0]+(x.ravel()+.5-w/2)*step,side)+
                    np.outer(center[1]+(h/2-.5-y.ravel())*step,up)+eye*((bounds@eye).max()+span))
            tol=step*1.6
            row,img=compare(ref,dst,origin,-eye,(h,w),step,tol,names,skins)
            image='context-%02d.png'%len(results)
            Image.fromarray(img).save(dest/image)
            results.append(dict(row,image=image,eye=eye.tolist(),up=up.tolist(),
                                pitch=float(step),tolerance=float(tol),shape=[int(h),int(w)]))
    write(dest/'context.json',dict(diagnostic_only=True,views=results))
    return {key:sum(row['counts'][key] for row in results) for key in results[0]['counts']}
