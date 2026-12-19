"""Exterior reconstruction from group 61. Coordinates in input units."""
import numpy as np
from hybridfit.codec import Spec, checked, controls, prism, entry
from hybridfit.primitive import cylinder

F = 2.5
HALF = .031
# Lower boundary, upper boundary, and shared vertical section midpoints.
B = [[0.0, 1.538, -0.717],
     [0.520694, 1.538, -0.641],
     [1.003544, 1.538, -0.330053],
     [1.27463, 1.538, -0.013573],
     [1.395979, 1.538, 0.432798],
     [1.395413, 1.538, 0.989799],
     [1.157354, 1.538, 1.496202],
     [0.838526, 1.538, 1.956161],
     [0.45, 1.538, 2.131421]]
T = [[0.0, 2.217464, -0.101206],
     [0.288464, 2.217138, -0.072536],
     [0.503995, 2.22051, 0.068362],
     [0.676542, 2.216742, 0.260233],
     [0.651108, 2.220633, 0.466295],
     [0.514005, 2.217602, 0.638665],
     [0.360567, 2.22209, 0.824072],
     [0.3621, 2.147481, 1.450192],
     [0.352932, 2.065827, 2.039006]]
M = [[0.0, 1.907654, -0.472391],
     [0.783025, 1.875914, -0.19878],
     [1.171481, 1.825317, 0.461454],
     [0.902116, 1.92941, 1.25841],
     [0.437, 1.780616, 2.242]]

def polygons(b,t,m):
    return np.array([[b[i],b[i+2],t[i+2],t[i],b[i+1],m[i//2+1],t[i+1],m[i//2]]
                     for i in range(0,len(b)-1,2)])

def curved(nodes,half,mids=None):
    q=np.asarray(nodes)*F
    v=(q+np.roll(q,-1,0))/2
    for i,p in (mids or {}).items():v[i]=np.array(p)*F
    return Spec(q,v,pos=q[0],scale=[half*F/10]*3,thickness=10.)

def slab(xz,y0,y1,bows):
    y=(y0+y1)/2
    return curved([[x,y,z] for x,z in xz],(y1-y0)/2,
                  {i:[x,y,z] for i,(x,z) in bows.items()})

def build():
    out={}
    def add(name,sp,kind='coons'):
        checked(sp)
        out['shell_'+name]=(sp,kind)
    for sign,side in [(1,'p'),(-1,'n')]:
        for i,a in enumerate(polygons(B,T,M)):
            q=a*[sign,1,1]*F
            add(side+str(i),Spec(q[:4],q[4:],pos=q[0],scale=[HALF*F/10]*3,thickness=10.))

    # Right hand lip is recessed behind the sight. The left is continuous.
    for name,start,end,nose in [('cheek_n',-.469,-.305,2.344),
                                ('cheek_p',.406,.469,2.293)]:
        x=(start+end)/2
        add(name,curved([[x,1.52,1.96],[x,1.52,2.144],[x,2.091,2.098],[x,2.117,1.907]],
            (end-start)/2,{1:[x,1.82,nose],3:[x,1.814,2.016]}))
    # The lower flange sits entirely below the adjoining deck.
    p,d,m=cylinder([0,1.4543,.8556],[0,1.532,.8556],1.0982)
    add('ring',controls(p*F,d*F,m*F),'circle')
    add('bottom_a',slab([[-1.371,.25],[-.891,-.409],[.891,-.409],[1.371,.25]],1.5194,1.581,
                          {0:(-1.2,-.128),1:(0,-.734),2:(1.2,-.128)}))
    add('bottom_b',slab([[-1.367,.217],[1.367,.217],[1.189,1.462],[-1.189,1.462]],
                          1.5194,1.581,{1:(1.414,.857),3:(-1.414,.857)}))
    add('bottom_c',slab([[-1.203,1.434],[1.203,1.434],[.562,2.113],[-.562,2.113]],
                          1.5194,1.581,{1:(.953,1.838),3:(-.953,1.838)}))
    add('sill',prism([[-.392,1.56,2.073],[.392,1.56,2.073],[.392,1.56,2.115],[-.392,1.56,2.115]],
                     [0,.07,0],F),'prism')
    add('crown',slab([[-.414,.007],[.414,.007],[.485,.671],[-.485,.671]],2.18,2.271,
                      {0:(0,-.132),1:(.711,.346),2:(0,.688),3:(-.711,.346)}))
    add('deck',curved([[.468,2.23,.578],[-.468,2.23,.578],[-.395,2.083,1.925],[.395,2.083,1.925]],
                      .041,{1:[-.431,2.171,1.252],3:[.431,2.171,1.252]}))
    # Sloped rear of the sight port (61/1725) and the actual scope (66/1891).
    add('recess',prism([[.305,1.55,1.8797],[.415,1.55,2.1644],
                        [.415,2.021,2.1644],[.305,2.085,1.8797]],
                       [0,0,-.06],F),'prism')
    p,d,m=cylinder([.3693,1.7971,1.1911],[.3693,1.795,2.22479],.0156)
    add('scope',controls(p*F,d*F,m*F),'circle')
    return out

def examine():
    from arcfit import discover,metrics
    from relief import solid
    import trimesh as tr
    body=build()
    rec={k:entry(sp,kind,[k]) for k,(sp,kind) in body.items()}
    geo={k:solid(sp,F) for k,(sp,_) in body.items()}
    (arc,)=discover(dict(records=rec,game_units_per_source=F),{k:dict(layer='turret') for k in rec})
    print(len(body),arc.pos,arc.N,metrics(arc.actual(),arc.order))
    union=tr.boolean.union(list(geo.values()),engine='manifold')
    print('union',union.is_volume,union.body_count,union.volume)
    return geo,arc

if __name__=='__main__':examine()
