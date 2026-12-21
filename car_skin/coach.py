"""Reusable millimetre authoring functions. Keep all measurements in one frame."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from skin import Spec, Surface, publish, read_bsg
from survey import offsets

MIRROR=np.array([-1.,1.,1.])

def mirror(p):
    return np.asarray(p)*MIRROR

def edge(a,b):
    return frozenset(tuple(np.round(p,5)) for p in (a,b))

def outline(s,scale):
    m=s.machine(s.grid()[0])*1000/scale
    return np.vstack([m[0,:-1],m[:-1,-1],m[-1,:0:-1],m[:0:-1,0]])

def fit_pane(points,corners,mids=None,scale=2.,steps=7):
    """Fit a single pane to an open rim. Start from visually chosen cyclic corners."""
    points=np.asarray(points,float)
    corners=np.asarray(corners,float)
    if corners.shape!=(4,3) or len(points)<4 or scale<=0:
        raise ValueError('Need 4 corners, an open rim and positive scale')
    if not np.isfinite(points).all() or points.ndim!=2 or points.shape[1]!=3:
        raise ValueError('Invalid rim samples')
    if mids is None:
        centres=(corners+np.roll(corners,-1,axis=0))*.5
        # A 1 mm finite difference often cannot escape the straight-edge threshold.
        nearest=points[np.linalg.norm(points[None]-centres[:,None],axis=2).argmin(axis=1)]
        length=np.linalg.norm(corners-np.roll(corners,-1,axis=0),axis=1)
        valid=np.linalg.norm(nearest-centres,axis=1)<length*.44
        nearest=np.where(valid[:,None],nearest,centres)
        options=[fit_pane(points,corners,m,scale,steps) for m in (centres,nearest)]
        def score(item):
            v,control=item
            x=np.vstack([v,list(control.values())])*scale/1000
            s=Surface(Spec(x[:4],x[4:],scale=(.1,)*3,pos=x[0]))
            return np.linalg.norm(offsets(points,outline(s,scale)))
        return min(options,key=score)
    start=np.vstack([corners,mids]).reshape(24)
    # Penalize drifting corners. Give the arched sides freedom to move.
    def residual(x):
        p=x.reshape(8,3)*scale/1000
        s=Surface(Spec(p[:4],p[4:],scale=(.1,)*3,pos=p[0]))
        rim=outline(s,scale)
        return np.r_[offsets(points,rim).ravel(),
                     (x-start)*np.repeat([1.,.055],12)]
    x=start.copy()
    for _ in range(steps):
        val=residual(x)
        jac=np.column_stack([residual(x+shift)-val for shift in np.eye(24)])
        step=np.linalg.lstsq(jac,-val,rcond=None)[0]
        x=min((x+k*step for k in (0,.125,.25,.5,1)),key=lambda u:np.linalg.norm(residual(u)))
    v=x.reshape(8,3)
    return v[:4],dict(enumerate(v[4:]))

class Car:
    def __init__(self,scale=2.):
        if not 0<scale<100:
            raise ValueError('Expected game units per metre')
        self.scale=scale
        self.parts={}
        self.curves={}

    def panel(self,name,vertices,paint='body',*,mm=.5,bows=None,pair=False,group='shell'):
        """bows[j] is a point on the arc from vertex j to the next. Indices start at zero."""
        v=np.asarray(vertices,float)
        if v.shape not in ((4,3),(3,3)) or mm<=0 or mm*self.scale>2000:
            raise ValueError(f'{name}: check thickness or vertex count')
        for label,p,factor in ([(name+'_R',v,1),(name+'_L',mirror(v),MIRROR)]
                               if pair else [(name,v,1)]):
            if label in self.parts:
                raise ValueError(f'Duplicate name {label}')
            for j,m in (bows or {}).items():
                a=edge(p[j],p[(j+1)%len(p)])
                mid=np.asarray(m,float)*factor
                if a in self.curves and np.linalg.norm(self.curves[a]-mid)>.0001:
                    raise ValueError(f'Edges have different midpoints at {label} / {j}')
                self.curves[a]=mid
            self.parts[label]=(group,paint,p,mm)

    def band(self,name,a,b,paint='body',**kw):
        """Span both sides, from positive half-width points a and b."""
        self.panel(name,[mirror(a),a,b,mirror(b)],paint,**kw)

    def axle(self,name,x,y,z,radius,width):
        angles=np.arange(8)*np.pi/4
        p=[[x,y+radius*np.cos(a),z+radius*np.sin(a)] for a in angles]
        self.panel(name,p[::2],'tyre',mm=width,bows=dict(enumerate(p[1::2])),
                   pair=True,group='wheels')

    def build(self):
        result={}
        for name,(group,paint,p,mm) in self.parts.items():
            c=[self.curves.get(edge(a,b),(a+b)*.5) for a,b in zip(p,np.roll(p,-1,axis=0))]
            result[name]=(group,paint,p*self.scale/1000,np.array(c)*self.scale/1000,
                          max(.005,mm*self.scale/200))
        return result

    def save(self,path,budget,core_mm=(0,300,0),palette=None,replace=False):
        path=Path(path)
        report=publish(self.build(),path,budget,palette,np.array(core_mm)*self.scale/1000,
                       replace=replace)
        report.update(scale=self.scale,groups=dict(Counter(x[0] for x in self.parts.values())))
        report['index']=[dict(index=i,name=k,guid=gid,paint=self.parts[k][1])
                         for i,(k,(gid,_)) in enumerate(zip(self.parts,read_bsg(path)))]
        path.with_suffix('.parts.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        return report
