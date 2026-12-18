# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Intrinsic frames, diverse view selection and tight perspective fit. NumPy only."""
import numpy as np, hashlib

def unit(v):
    a=np.asarray(v,dtype=float)
    n=np.linalg.norm(a)
    if n<1e-14: raise ValueError('Cannot determine an axis')
    return a/n

def frame(tri,override=None):
    if override:
        y=unit(override['up']);x=unit(np.cross(y,override['front']))
        return np.stack([x,y,np.cross(x,y)]),[]
    c=tri.mean(1)
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    w=np.linalg.norm(cross,axis=1)
    if w.sum()==0:raise ValueError('Empty mesh surface')
    w=w/w.sum()
    n=cross/np.maximum(np.linalg.norm(cross,axis=1)[:,None],1e-30)
    val,e=np.linalg.eigh((w[:,None]*n).T@n)
    y=e[:,-1]
    for _ in range(6):
        dots=n@y
        y=unit(n.T@(w*dots**17))
    center=w@c
    v=tri.reshape(-1,3)-center
    c-=center
    h=c-np.outer(c@y,y)
    eig,H=np.linalg.eigh((w[:,None]*h).T@h)
    z=H[:,-1]
    warnings=[]
    if val[-1]<val[-2]*1.12:warnings.append('ambiguous up axis')
    if eig[-1]<eig[-2]*1.4:warnings.append('ambiguous longitudinal axis')
    # The longer end of the projection from the area centroid is the default positive axis.
    axes=[]
    for a,label in [(y,'up'),(z,'front')]:
        p=v@a
        if abs(p.max()+p.min())<.04*np.ptp(p):warnings.append('ambiguous '+label+' sign')
        axes.append(a if p.max()>=-p.min() else -a)
    y,z=axes;x=unit(np.cross(y,z))
    return np.stack([x,y,np.cross(x,y)]),warnings

def rng_for(key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little'))

def sphere(count,key):
    rng=rng_for(key)
    i=np.arange(count)
    h=2*(i+rng.uniform(.2,.8))/count-1
    t=i*np.pi*(3-np.sqrt(5))+rng.uniform(0,2*np.pi)
    r=np.sqrt(1-h*h)
    return np.stack([r*np.cos(t),h,r*np.sin(t)],axis=1)

def sample(tri,count,key):
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    w=np.linalg.norm(cross,axis=1)
    if not np.any(w):return np.empty((0,3)),np.empty((0,3))
    rng=rng_for(key)
    idx=rng.choice(len(w),count,p=w/w.sum())
    p=(tri[idx]*rng.dirichlet(np.ones(3),count)[:,:,None]).sum(1)
    return p,cross[idx]/w[idx,None]

def select(tri,axes,key,count=7):
    # Maximise visibility of rarely sampled normals and directional diversity.
    _,N=sample(tri,1400,key)
    dirs=sphere(160,key)@axes
    dots=abs(N@dirs.T)
    score=np.zeros(len(dirs));seen=np.zeros(len(N));selected=[]
    for j in range(count):
        gain=np.maximum(0,dots-seen[:,None]).mean(0)
        score=gain+.075*(1-np.max(abs(dirs@dirs[selected].T),axis=1) if selected else 1)
        if selected:score[selected]=-1
        i=int(score.argmax());selected.append(i);seen=np.maximum(seen,dots[:,i])
    return dirs[selected]

def overview(tri,axes,key):
    points,normals=sample(tri,1900,key)
    shape=np.ptp(points@axes.T,axis=0)
    aspect=shape[0]/max(shape[2],1e-10)
    choices=sphere(600,key)
    x,y,z=choices.T
    directions=choices@axes
    dots=abs(normals@directions.T)
    richness=(dots*(1-dots)).mean(0)
    roles={'front quarter +':(x>.23)&(z>.26)&(y>.20)&(y<.57),
           'front quarter -':(x<-.23)&(z>.26)&(y>.14)&(y<.54),
           'front':(z>.965)&(y>0),'rear':(z<-.77)&(y>.18),
           'side':(abs(x)>.967)&(y>=0),'plan':y>.975,'belly':y<-.95,
           'low':(z>.43)&(y<-.12)&(y>-.39)}
    for name,ok in roles.items():
        score=richness.copy()
        if 'quarter' in name:score-=.09*abs(abs(x)/np.maximum(z,.01)-np.sqrt(aspect))
        if not ok.any():raise ValueError('No view in sector')
        yield name,directions[np.where(ok,score,-np.inf).argmax()]

def fit(points,eye,axes,aspect=5/3,lens=52,margin=.88):
    eye=unit(eye)
    hint=axes[1] if abs(eye@axes[1])<.92 else axes[0]
    right=unit(np.cross(hint,eye));up=np.cross(eye,right)
    M=np.stack([right,up,eye]);p=points@M.T
    # Solve both sides of each perspective frustum, including the nearest point.
    reach=18/lens*margin/np.array([1,aspect])
    span=max(np.linalg.norm(np.ptp(p,axis=0)),1e-10)
    a=np.max(p[:,:2]+p[:,2:]*reach,axis=0)
    b=np.min(p[:,:2]-p[:,2:]*reach,axis=0)
    depth=max(((a-b)/(2*reach)).max(),p[:,2].max()+span*.1)
    eye_world=np.r_[(a+b)*.5,depth]@M
    extent=(np.abs((p[:,:2]-(a+b)*.5)/(depth-p[:,2:]))/reach*margin).max()
    return dict(eye=eye_world.tolist(),right=right.tolist(),up=up.tolist(),out=eye.tolist(),
                lens=lens,span=float(span),extent=float(extent))
