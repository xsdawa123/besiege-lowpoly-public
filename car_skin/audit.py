"""Inspect a car shell using thick triangle intersections and surface normals."""
import argparse
import json
import numpy as np
from skin import Surface, read_bsg, validate
from preview import unit

def pierces(t,p):
    # Three edges of p against the triangle t. Coplanar-only contacts may be missed.
    a=t[:,0,None]
    b,c=t[:,1,None]-a,t[:,2,None]-a
    n=np.cross(b,c)
    d=p-a
    def dot(x,y):
        return (x*y).sum(-1)
    dist=dot(d,n)
    den=dist-np.roll(dist,-1,1)
    with np.errstate(invalid='ignore',divide='ignore'):
        u=dist/den
        q=d+(np.roll(d,-1,axis=1)-d)*u[:,:,None]
        s=dot(np.cross(q,c),n)/dot(n,n)
        r=dot(np.cross(b,q),n)/dot(n,n)
    return ((u>=-1.e-5)&(u<=1.00001)&(s>=-1.e-5)&(r>=-1.e-5)&(s+r<=1.00001)).any()

def touches(first,second):
    a,x,y,lo,hi=first
    b,v,w,left,right=second
    ia=np.flatnonzero(((x<=right)&(y>=left)).all(1))
    ib=np.flatnonzero(((v<=hi)&(w>=lo)).all(1))
    for ix in range(0,len(ia),100):
        sl=ia[ix:ix+100]
        r,c=np.where(((x[sl,None]<=w[ib])&(y[sl,None]>=v[ib])).all(2))
        if len(c):
            t,p=a[sl[r]],b[ib[c]]
            if pierces(t,p) or pierces(p,t):
                return True
    return False

def normal_score(s,xyz,faces):
    n=s.grid()[1].reshape(-1,3)
    outer=faces[:4*s.width*s.height]
    t=xyz[outer]
    tn=unit(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]))
    vn=unit(np.vstack([n,-n])[outer].mean(1))
    dot=(tn*vn).sum(1).reshape(s.height,s.width,4)
    if not s.quad:
        dot[0,:,[0,2]]=1   # collapsed edge at triangle apex
    return float(min(np.linalg.norm(n,axis=1).min(),dot.min()))

def audit(path,budget):
    report=validate(path,budget)
    bounds=[]
    suspects=[]
    for idx,(guid,spec) in enumerate(read_bsg(path)):
        s=Surface(spec)
        xyz,f=s.mesh()
        score=normal_score(s,xyz,f)
        if score<=0 or not np.isfinite(score):
            suspects.append(dict(index=idx,guid=guid,score=score))
        t=xyz[f].astype(float)
        bounds.append((t,t.min(1),t.max(1),t.min((0,1)),t.max((0,1))))
    lo=np.array([item[3] for item in bounds])
    hi=np.array([item[4] for item in bounds])
    links={k:set() for k in range(len(bounds))}
    for i,item in enumerate(bounds):
        for j in np.flatnonzero(((hi[:i]>=lo[i])&(lo[:i]<=hi[i])).all(1)).tolist():
            if touches(item,bounds[j]):
                links[i].add(j)
                links[j].add(i)
    groups=[]
    while links:
        todo=[next(iter(links))]
        seen=set(todo)
        while todo:
            nxt=links.pop(todo.pop())-seen
            seen.update(nxt)
            todo.extend(nxt)
        groups.append(sorted(seen))
    groups.sort(key=len,reverse=True)
    report.update(normal_suspects=suspects,components=len(groups),
                  largest=len(groups[0]),smaller=groups[1:])
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('save')
    p.add_argument('--budget',type=int,required=True)
    p.add_argument('--strict',action='store_true')
    args=p.parse_args()
    result=audit(args.save,args.budget)
    print(json.dumps(result,indent=2))
    if args.strict and (result['normal_suspects'] or result['components']!=1):
        raise SystemExit(1)
