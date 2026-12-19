"""Four independent skins per measured belt. Canonical Y up, Z front. Only visual geometry."""
from pathlib import Path
import numpy as np
from hybridfit.codec import Spec,prism,controls,load
from hybridfit.primitive import cylinder

def groups(p):
    names=load(p/'input/input.json')['groups']
    return {role:[i for i,n in enumerate(names) if role+'_' in n.lower()] for role in ('track','wheel','suspension')}

def wheels(p,gr,f,body_half=None):
    raw=np.load(p/'input/mesh.npz');offset=raw['offsets']
    def bounds(i):
        v=raw['v'][raw['f'][offset[i]:offset[i+1]]].reshape(-1,3)
        return v.min(0),v.max(0)
    if not gr['track'] or len(set(gr['track']))!=len(gr['track']):
        raise ValueError('one distinct source group per belt')
    assigned=[]
    out={}
    for j,i in enumerate(gr['track']):
        a,b=bounds(i);X=(a[0]+b[0])/2;W=b[0]-a[0]
        row=[]
        for k in gr['wheel']:
            u,v=bounds(k)
            if abs((u[0]+v[0])/2-X)>W*.6:continue
            assigned.append(k)
            c=(u+v)/2;r=np.mean((v-u)[1:])*.5
            row.append([*c[1:],r,u[0],v[0]])
        row=np.array(sorted(row,key=lambda x:x[1]))
        if len(row)<4:raise ValueError('identify road wheels, idler and drive first')
        ground=row[row[:,0]-row[:,2]<a[1]+.17*(b[1]-a[1])]
        if len(ground)<2:raise ValueError('road row')
        t=np.clip(np.median(ground[:,0]-ground[:,2])-a[1],W*.068,W*.13)
        lo=a[1]+t*.68
        upper=row[row[:,0]>np.quantile(row[:,0],.6)]
        if not len(upper):
            upper=row
        hi=min(b[1]-t*.5,np.median(upper[:,0]+upper[:,2])+t*.19)
        side=np.sign(X)
        # Only extend the hidden inner face of end wheels and upper rollers.
        for l,(y,z,r,x1,x2) in enumerate(row):
            if body_half and y-r>lo+2*t:
                if side>0:x1=min(x1,body_half-W*.06)
                else:x2=max(x2,-body_half+W*.06)
            q,d,m=cylinder(np.array([x1,y,z])*f,np.array([x2,y,z])*f,r*f)
            out[f'wheel_{j}_{l}']=controls(q,d,m),'circle'
        if body_half:
            xx=np.array([body_half-W*.06,min(abs(ground[:,3:]).mean(1))-.08*W])*side
            z0,z1=ground[[0,-1],1];y0=np.median(ground[:,0]);y1=y0+W*.46
            q=[[x,y,z0] for x,y in [(xx[0],y0),(xx[1],y0),(xx[1],y1),(xx[0],y1)]]
            out[f'suspension_{j}']=prism(q,[0,0,z1-z0],f),'prism4'
        # Overlap under the neighbouring segment, offset corners across the width.
        ends=[]
        for direction,end,road in [(-1,row[0],ground[0]),(1,row[-1],ground[-1])]:
            y,z,r=end[:3];bottom=road[1]+direction*.16*road[2]
            top=z-direction*.3*r
            rim=(a[2] if direction<0 else b[2])-direction*t*.46
            ends.append(([lo,bottom],[hi,top],[y-.24*r,rim]))
        for h in [0,1]:
            y=(lo,hi)[h]
            zz=[ends[0][h][1]-.33*t,ends[1][h][1]+.33*t]
            pts=np.array([[x,y,z] for x,z in [(a[0],zz[0]),(b[0],zz[0]),(b[0],zz[1]),(a[0],zz[1])]])*f
            out[f'track_{j}_straight{h}']=Spec(pts,(pts+np.roll(pts,-1,0))/2,pos=pts[0],scale=[t*f/20]*3,thickness=10.),'prism4'
        for h,(c,d,e) in enumerate(ends):
            u,v=a[0]+W*.007,b[0]-W*.007
            pts=np.array([[u,*c],[v,*c],[v,*d],[u,*d]])*f
            mids=(pts+np.roll(pts,-1,0))/2;mids[[1,3],1:]=np.array(e)*f
            out[f'track_{j}_end{h}']=Spec(pts,mids,pos=pts[0],scale=[t*f/20]*3,thickness=10.),'coons'
    if len(set(assigned))!=len(assigned) or sorted(gr['wheel'])!=sorted(assigned):raise ValueError('running gear assignment')
    return out
