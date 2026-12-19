"""Recover a narrow skew recess through stacked covers, using sub-pixel source probes."""
import numpy as np
import trimesh as tr
from seams import rays,engine
from relief_cast import slab

def measure(fit,c,a,b):
    with np.errstate(invalid='ignore'):
        iy,ix=np.where(np.isfinite(a)&(b-a>3*c['tolerance']))
    q=np.asarray(c['origin'])+np.outer((ix+.5)*c['step'],c['col'])+np.outer((iy+.5)*c['step'],c['row'])
    if len(q)<8 or np.ptp(q[:,2])>.03*np.ptp(q[:,0]):raise ValueError('not a narrow transverse gap')
    xs=np.linspace(*np.quantile(q[:,0],[.04,.96]),81)
    z0=np.median(q[:,2]);step=c['step'];zs=z0+np.linspace(-3,3,601)*step
    src=fit.tri[np.isin(fit.ids,c['parts'])].reshape(-1,3)
    mesh=tr.Trimesh(src,np.arange(len(src)).reshape(-1,3),process=False)
    h=src[:,1].max()+mesh.scale
    pts=np.array([[x,h,z] for x in xs for z in zs])
    depth=(h-rays(engine(mesh),pts,[0,-1,0])).reshape(len(xs),-1)
    low=depth<np.nanmedian(depth)-c['tolerance']*3
    edges=[];values=[]
    for x,row,d in zip(xs,low,depth):
        hits=np.flatnonzero(row)
        if len(hits)<2 or hits[0]==0 or hits[-1]==len(zs)-1 or np.diff(hits).max()>1:continue
        edges.append([x,zs[hits[0]]-.005*step,zs[hits[-1]]+.005*step])
        values.extend(d[hits])
    if len(edges)<len(xs)*.7:raise ValueError('gap not confirmed in source')
    x,l,r=np.array(edges).T
    lines=np.array([np.polyfit(x,v,1) for v in (l,r)])
    if max(abs(v-np.polyval(line,x)).max() for v,line in zip((l,r),lines))>.1*step:raise ValueError('nonlinear slot')
    return lines,float(np.median(values)),q[:,0].min()-step*.5

def make_slot(fit,c,a,b,new):
    lines,floor,edge=measure(fit,c,a,b)
    f=fit.scale
    shell,cover=sorted(c['parts'],key=lambda i:len(fit.rows[i]['units']),reverse=True)
    if len(fit.rows[cover]['units'])!=1:raise ValueError('ambiguous cover')
    top=fit.rows[cover]['units'][0]
    keys=fit.rows[shell]['units']
    bulk=max(keys,key=lambda k:fit.geo[k].volume)
    main=fit.geo[bulk];bounds=main.bounds
    back=max((k for k in keys if fit.geo[k].bounds.mean(0)[2]<bounds[0,2]),key=lambda k:fit.geo[k].volume)
    keel=max((k for k in keys if fit.geo[k].bounds.mean(0)[1]<bounds[0,1]),key=lambda k:fit.geo[k].volume)
    xb,yb,zb=fit.geo[top].bounds.T
    zl,zr=[np.polyval(line,xb) for line in lines]
    cut=(zl.min()+zr.max())/2
    ridge=max((k for k in keys if fit.geo[k].bounds[0,2]<cut<fit.geo[k].bounds[1,2] and
                fit.geo[k].bounds[0,0]<edge<fit.geo[k].bounds[1,0]),key=lambda k:fit.geo[k].bounds[1,1])
    if len({bulk,back,keel,ridge,top})!=5:raise ValueError('unsupported stacking')
    if not (np.all(zl<zr) and zb[0]<cut<zb[1] and bounds[0,1]<floor<yb[0]):raise ValueError('slot bounds')
    lo=zl.min()-1.5*c['step'];hi=zr.max()+1.5*c['step']
    base={}
    q,t,d=fit.coords(bulk)
    if np.ptp(q[:2,2])>.001*main.scale or q[0,2]>cut:raise ValueError('bulk winding')
    q[:2,2]=hi;t[0,2]=hi
    base[bulk]=slab(f,q+d,t+d,-2*d)
    q,t,d=fit.coords(back)
    if abs(q[0,2]-q[3,2])>.001*main.scale:raise ValueError('end cap')
    t[[0,2],2]+=(lo-q[0,2])*.5;q[[0,3],2]=lo;t[3,2]=lo
    base[back]=slab(f,q+d,t+d,-2*d)
    q,t,d=fit.coords(keel)
    if abs(d[2])<.2*main.scale or q[0,1]<q[3,1]:raise ValueError('keel section')
    # Bring the backing to the observed slot depth, retaining the bottom footprint.
    for j,i in [(1,1),(3,0)]:
        t[j,0]=.92*q[i,0]+.08*q[3-i,0]
        t[j,1]=q[i,1]
    q[:2,1]=floor;t[0,1]=floor
    base[keel]=slab(f,q+d,t+d,-2*d)
    # Estimate the transverse slope from the original cover vertices.
    raw=fit.tri[fit.ids==cover].reshape(-1,3)
    near=raw[abs(raw[:,2]-cut)<.015*np.ptp(zb)]
    if len(near)<4:raise ValueError('no lip samples')
    ys=[]
    for x in xb:
        pts=near[abs(near[:,0]-x)<.12*np.ptp(xb)]
        if not len(pts):raise ValueError('missing lip')
        ys.append(np.quantile(pts[:,1],.95))
    for k,l,r in [(top,[zb[0]]*2,zl),(new,zr,[zb[1]]*2)]:
        q=np.array([[xb[0],ys[0],l[0]],[xb[1],ys[1],l[1]],[xb[1],ys[1],r[1]],[xb[0],ys[0],r[0]]])
        base[k]=slab(f,q,(q+np.roll(q,-1,0))/2,np.array([0.,-max(ys)+yb[0]-.1*np.ptp(yb),0.]))
    def variants():
        v,m,d=fit.coords(ridge);x=abs(d[0]);center=v[0,0]
        if not 0<edge-center<x:raise ValueError('requires right-hand overlap')
        for trim in [.7,.8,.6,.9,1.0]:
            S=base.copy()
            w=(edge-center)*trim;w2=(edge-center)*1.06
            q=np.array([[center-x,*v[1,1:]],[center+w,*v[1,1:]],[center+x,*v[2,1:]],[center-x,*v[2,1:]]])
            t=(q+np.roll(q,-1,0))/2;t[1]=[center+w2,*m[1,1:]];t[3]=[center-x,*m[1,1:]]
            S[ridge]=slab(f,q,t,np.array([0.,-abs(v[2,1]-v[3,1])*.98,0.]))
            yield dict(op='slot',taper=trim),S
    return variants(),{new:top},{shell,cover},dict(edge_lines=lines,floor=floor,start=edge,cover=top)
