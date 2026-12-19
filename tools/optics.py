"""Source-based visibility metrics and same-camera inspection of separate regions."""
import numpy as np, trimesh as tr
from scipy.spatial import cKDTree
from autoview import unit,select,frame
from hybridfit.ray import engine,cast

def raw_mesh(p,ids=None):
    raw=np.load(p/'input/mesh.npz')
    o=raw['offsets']
    f=raw['f'] if ids is None else np.concatenate([raw['f'][o[i]:o[i+1]] for i in ids])
    m=tr.Trimesh(raw['v'],f,process=False);m.remove_unreferenced_vertices()
    return m

def project(bounds,eye,n,span):
    eye=unit(eye);v=np.array([0,1,0.])
    if abs(v@eye)>.97:v=np.array([0,0,1.])
    x=unit(np.cross(v,eye));y=np.cross(eye,x)
    w,h=(abs(np.array([x,y]))@(bounds[1]-bounds[0]))*.515
    step=max(w,h)*2/n
    u,v=np.meshgrid(np.arange(-w,w,step),np.arange(h,-h,-step))
    origins=bounds.mean(0)+eye*span+np.outer(u.ravel(),x)+np.outer(v.ravel(),y)
    return origins,np.broadcast_to(-eye,origins.shape).copy(),u.shape

def score(src,focus,models,key,n=260,pairs=6):
    axes,warn=frame(src.triangles)
    b=focus.bounds;span=src.scale
    trees=list(map(engine,[src,*models]))
    angles=select(focus.triangles,axes,key,count=pairs)
    cloud=[[] for _ in trees];views=[]
    for normal in angles:
        for sign in (1,-1):
            o,d,_=project(b,sign*normal,n,span*2)
            hits=[]
            for t,bucket in zip(trees,cloud):
                p=cast(t,o,d);ok=np.isfinite(p[:,0]);hits.append(ok);bucket.append(p[ok])
            views.append(dict(eye=normal*sign,iou=[(hits[0]&k).sum()/max(1,(hits[0]|k).sum()) for k in hits[1:]]))
    raw,*xs=[np.vstack(z) for z in cloud]
    def inside(x):
        return x[np.all((x>=b[0]-span*1e-6)&(x<=b[1]+span*1e-6),axis=1)]
    tree=cKDTree(raw);sel=inside(raw)
    if len(sel)<100:raise ValueError('region hidden from selected views')
    result=[]
    for i,x in enumerate(xs):
        err=[cKDTree(x).query(sel,workers=3)[0],tree.query(inside(x),workers=3)[0]]
        if not len(err[1]):raise ValueError('missing region')
        a=np.mean([[e.mean(),np.quantile(e,.95)] for e in err],axis=0)
        result.append(dict(mean=a[0],p95=a[1],iou=np.mean([v['iou'][i] for v in views]),samples=[len(e) for e in err]))
    return dict(summary=result,views=views,warnings=warn,bounds=b)

def assess(base,candidate,L):
    lim={'mean':max(.002*L,base['mean']*.1),'p95':max(.005*L,base['p95']*.1),'iou':.005}
    delta={k:(candidate[k]-base[k])*(-1 if k=='iou' else 1) for k in lim}
    return dict(limit=lim,loss=delta,worse=[k for k in lim if delta[k]>0],failed=[k for k in lim if delta[k]>lim[k]])

def render(scene,eye,bounds,n,span):
    from PIL import Image
    o,d,shape=project(np.asarray(bounds),eye,n,span*2)
    pix=np.full((len(o),3),[233,236,232],float)
    ids,ray=engine(scene).intersects_id(o,d,multiple_hits=False)
    norm=scene.face_normals[ids].copy()
    norm[(norm@eye)<0]*=-1
    light=unit(np.array([.35,.94,.22])+.29*np.array(eye))
    c=np.maximum(0,norm@light)*.62+.37+np.abs(norm@unit(eye))*.13
    pix[ray]=c[:,None]*np.array([156,170,142])
    return Image.fromarray(pix.reshape(*shape,3).astype('uint8'))
