"""Geometric operators for a split cast shell with an annular seat (Y up, Z forward)."""
from dataclasses import replace
import numpy as np
from hybridfit.codec import Spec,checked
from seams import strip,inspect_data,boundary,engine
import trimesh as tr

def slab(f,a,b,h):
    q=(a+h/2)*f;m=(b+h/2)*f
    scale=np.maximum(abs(h)*f/20,np.linalg.norm(h)*f*.00075)
    return Spec(q,m,pos=q.mean(0),scale=scale,thickness=10.)

def paired_radii(points,center,radius):
    floor=points[:,1].min()
    bottom=np.unique(points[points[:,1]<floor+.001*radius],axis=0)
    radial=np.linalg.norm(bottom[:,[0,2]]-center,axis=1)
    modes,count=np.unique(np.round(radial/radius,3),return_counts=True)
    rings=[float(np.median(radial[abs(radial/radius-v)<.0006])) for v,n in zip(modes,count) if n>=10 and .55<v<1.1]
    if len(rings)<2 or not .06<(rings[-1]-rings[0])/radius<.38:raise ValueError('no measured annular opening')
    return floor,rings[0],rings[-1]

def ring(f,center,y,r,R,lift,depth,phase=-np.pi/3,count=3,correction=.24):
    band=R-r
    def pt(t,d,h):return np.array([center[0]+np.sin(t)*d,h,center[1]-np.cos(t)*d])
    for i in range(count):
        t=phase+(i+.5)*2*np.pi/count;u=np.pi/count+.001
        a=np.array([pt(t-u,r+.02*band,y),pt(t+u,r+.02*band,y),pt(t+u,R,y+lift),pt(t-u,R,y+lift)])
        b=(a+np.roll(a,-1,0))/2
        b[0]=pt(t,r+correction*band,y);b[2]=pt(t,R,y+lift)
        yield slab(f,a,b,np.array([0,depth,0]))

def reshell(fit,k,j,sign,width):
    a,b,d=fit.coords(k);sp=fit.spec(k)
    out=d*np.sign(d[j])*sign
    ratio=width/(2*abs(d[j]))
    return replace(sp,nodes=(a+out*(1-ratio))*fit.scale,mids=(b+out*(1-ratio))*fit.scale,scale=np.array(sp.scale)*ratio)

def find_case(fit,group):
    keys=fit.rows[group]['units']
    circles=[k for k in keys if fit.rec[k]['kind']=='circle']
    disk=max(circles,key=lambda k:fit.geo[k].volume)
    q,m,d=fit.coords(disk)
    C=q.mean(0)[[0,2]];cx,cz=C
    if np.argmax(abs(d))!=1:raise ValueError('seat axis')
    y,r,R=paired_radii(fit.tri[fit.ids==group].reshape(-1,3),C,np.linalg.norm(q[0,[0,2]]-C))
    labels={}
    for k in keys:
        if fit.rec[k]['kind']!='coons':continue
        q,b,d=fit.coords(k);x,h,z=q.mean(0)
        if abs(x-cx)<R*.1 and z<cz:role='floor'
        else:
            role=('+' if x>cx else '-')+('fore' if z>cz else 'aft')
            role+=('wall' if abs(d[0])>abs(d[1]) else 'roof' if h>y+.6*R else 'rim')
        if role in labels:raise ValueError('ambiguous shell profile')
        labels[role]=k
    seats=[]
    for k,m in fit.geo.items():
        if k in fit.fixed or k==disk or fit.rec[k]['kind']!='circle':continue
        if np.linalg.norm(m.bounds.mean(0)[[0,2]]-C)<.05*R and abs(m.bounds[1,1]-y)<.06*R and m.extents[0]>R:seats.append(k)
    if len(seats)!=1:raise ValueError('no unique adjacent pivot')
    if len(labels)!=11:raise ValueError('requires a centre floor with paired lower, upper and forward panels')
    return disk,labels,seats[0],C,y,r,R

def make_cast(fit,idx,new):
    disk,keys,seat,C,y,r,R=find_case(fit,idx)
    cx,cz=C;w=R-r;f=fit.scale
    parents={new[0]:disk,new[1]:disk,new[2]:keys['floor']}
    A,B,D=fit.coords(keys['floor']);A-=D*np.sign(D[1]);B-=D*np.sign(D[1])
    if not (A[0,0]<cx<A[1,0] and A[2,2]>A[1,2]):raise ValueError('floor winding')
    shared={};base={}
    for sign,prefix in [(1,'+'),(-1,'-')]:
        for name,ax,side,h in [('aftwall',0,sign,1.25*w),('forewall',0,sign,1.135*w),('aftroof',1,1,.43*w),('foreroof',1,1,.625*w)]:
            k=keys[prefix+name]
            base[k]=reshell(fit,k,ax,side,h)
        k=keys[prefix+'aftrim'];a,b,d=fit.coords(k);d*=np.sign(d[1]);a-=d;b-=d
        if not (a[3,2]>a[0,2] and a[2,1]<a[1,1] and (a[1,0]-a[0,0])*sign>0):raise ValueError('rim winding')
        shared[sign]=(k,a,b)
    sp=fit.spec(seat);reach=y-fit.geo[seat].bounds[1,1]+.18*w
    scales=np.array(sp.scale);scales[np.argmax(scales)]+=f*reach/20
    # Fit the visible upper flange from the original seat, not the diameter of the hidden stem.
    source=fit.tri[fit.ids==fit.owners[seat]].reshape(-1,3)
    top=source[source[:,1]>source[:,1].max()-.005*R]
    lip=np.quantile(np.linalg.norm(top[:,[0,2]]-C,axis=1),.95)
    origin=np.mean(sp.nodes,axis=0)
    old=np.mean(np.linalg.norm((np.array(sp.nodes)-origin)[:,[0,2]],axis=1))/f
    if abs(lip-R)>.03*R or abs(lip-old)>.23*R:raise ValueError('inconsistent seat diameter')
    def resize(q):
        return origin+(np.asarray(q)-origin)*lip/old+[0,f*reach/2,0]
    base[seat]=replace(sp,nodes=resize(sp.nodes),mids=resize(sp.mids),scale=scales)
    # Close the rear of the hollow shell where the two thick roof plates used to meet.
    a,_,d=fit.coords(keys['+aftroof']);a+=d*np.sign(d[1])
    width=abs(a[1,0]-cx);z=a[1,2]-.13*w;top=a[1,1]-.30*w
    low=np.mean([q[1][1,1] for q in shared.values()])-.30*w
    u=np.array([[cx-.85*width,low,z],[cx+.85*width,low,z],[cx+.89*width,top,z],[cx-.89*width,top,z]])
    v=(u+np.roll(u,-1,0))/2;v[0,2]=v[2,2]=a[0,2]+.135*w;v[2,1]=a[0,1]-.22*w
    base[new[2]]=slab(f,u,v,np.array([0,0,.89*w]))
    def variants():
        aft=np.mean([a[0,2] for _,a,b in shared.values()])
        end=cz-.805*r
        station=aft+(end-aft)*.47
        # Interpolate the pre-fit centre underside rather than moving one midpoint independently.
        pitch=np.interp(station,A[1:3,2],A[1:3,1])
        for trim,lift,curve in [(-.02,.54,.24),(-.01,.54,.24),(-.03,.54,.24),(-.02,.58,.23),(-.015,.54,.24),(-.025,.52,.245)]:
            S=base.copy();a=A.copy();b=B.copy()
            S.update(zip([disk,*new[:2]],ring(f,C,y,r,R,lift*w,1.08*w,correction=curve),strict=True))
            for sign,(k,edge,mid) in shared.items():
                v=edge.copy();u=mid.copy()
                j=1 if sign>0 else 0
                first=(A[j]+v[0])/2;first[1]=A[j,1]+.005*w;first[2]=aft
                last=np.array([cx+sign*.845*r,y+.235*w,end])
                knot=np.array([v[3,0],pitch+trim*w,station])
                v[0]=first;v[3]=last;u[3]=knot;u[0]=(v[0]+v[1])/2
                u[2]=[cx+sign*.94*R,y+.44*w,cz-.478*r]
                S[k]=slab(f,v,u,np.array([0,1.92*w,0]))
                a[j]=first;a[3-j]=last;b[1 if sign>0 else 3]=knot
            b[0,1]=a[0,1]-.01*w;b[2]=(a[2]+a[3])/2;b[2,2]=cz-r-.2*w
            S[keys['floor']]=slab(f,a,b,np.array([0,.715*R,0]))
            if any(checked(S[k]).height!=checked(S[keys['floor']]).height for k,_,_ in shared.values()):continue
            yield dict(op='annular seat',pitch=pitch+trim*w,lift=lift,correction=curve),S
    return variants(),parents,{idx,fit.owners[seat]},dict(center=C,inner=r,outer=R,base=y,seat_before=old,seat_after=lip,floor=keys['floor'],rims=[v[0] for v in shared.values()])

def verify_rim(fit,actual,info,parents):
    _,_,groups=inspect_data(fit.root,fit.folder)
    result=[]
    for row,F,P,L,R,B in groups:
        if info['floor'] not in F:continue
        V=engine(tr.util.concatenate([m for k,m in actual.items() if parents.get(k,k) in row['units']]))
        for p in P:
            if info['floor'] not in (p.a,p.b) or not set(info['rims']).intersection([p.a,p.b]):continue
            for ang in [-22,-10,0,10,22]:
                risk,measure,_=strip(p,F,L,R,61,137,ang)
                pre,post=measure(B),measure(V)
                if pre['jump'] is None:continue
                result.append(dict(pair=[p.a,p.b],angle=ang,protected=risk,
                   before=pre['jump']*p.length,after=post['jump']*p.length,p90=post['p90']*p.length))
    if len([r for r in result if not r['angle'] and r['after']<1e-4])!=2:raise ValueError('unverified rim')
    return result
