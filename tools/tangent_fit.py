# Besiege LowPoly | Copyright (c) 2026 xsd
"""Trial repair for measured smooth boundaries. Never infer a smooth join from proximity alone."""
from dataclasses import replace, asdict
import numpy as np
from hybridfit.codec import checked, sample
from flowlines import orientation


def candidates(specs, seams, locked, scale, *, steps=125, stiffness=1., expand=True, rim=0.):
    """Fit the two outer surfaces together. Return controls, not welded preview normals."""
    import torch as t
    from hybridfit.smooth import paths, spline, unit
    from visual import seam
    from skin_network import registry
    from scipy.optimize import minimize
    if not np.isfinite([scale,stiffness]).all() or min(scale,stiffness)<=0 or steps<=0:
        raise ValueError('Invalid tangent fit settings')
    used=[c for c in seams if c.get('solve') and c.get('design')=='shared']
    islands={}
    for c in used:
        for k,i,side in (c['a'],c['b']):
            if islands.setdefault(k,c['solve'])!=c['solve'] or side not in (-1,1) or i not in range(4):
                raise ValueError('Inconsistent seam graph')
    if not used:
        return specs,dict(status='no declared smooth boundaries')
    keys=list(islands)
    slots,caps,frozen,ties=registry(specs,islands,set(locked)&set(keys))
    for c in used:
        def trace(s):
            k,i,_=s
            return slots[k][[i,4+i,(i+1)%4]]
        a,b=trace(c['a']),trace(c['b'])
        if not np.array_equal(a,b[::-1]) and not np.array_equal(a,b):
            raise ValueError('Shared seam must have common controls')
    q=np.zeros((len(caps),3))
    signs={}
    for c in used:
        for k,i,side in (c['a'],c['b']):
            if signs.setdefault(k,side)!=side:raise ValueError('Two exteriors on a single sheet')
    surf=[checked(specs[k]) for k in keys]
    for k in keys:q[slots[k]]=np.vstack((specs[k].nodes,specs[k].mids))
    base=t.tensor(q)
    caps=np.minimum(caps,scale*.015)
    caps[list(frozen)]=0
    cap=t.tensor(caps[:,None])
    # One edge path per sheet edge. Keep coincident controls tied throughout.
    ids=np.stack([slots[k] for k in keys])
    edges=np.stack([ids[:,:4],np.roll(ids[:,:4],-1,axis=1)],axis=2).reshape(-1,2)
    linear=t.tensor(np.stack([s.linear for s in surf]),dtype=t.float64)
    inv=t.linalg.inv(linear)
    thick=t.tensor([float(s.h)*signs[k] for s,k in zip(surf,keys)],dtype=t.float64)
    straight=np.array([[e.straight for e in s.edges]for s in surf])
    dims=np.array([[s.width,s.height]for s in surf])
    flex=set()
    if expand:
        for c in used:
            for k,i,_ in (c['a'],c['b']):
                r=keys.index(k)
                for j in ((i+1)%4,(i+3)%4):
                    if slots[k][4+j] not in frozen:flex.add(slots[k][4+j])
        for r,k in enumerate(keys):
            for j in range(4):
                if slots[k][4+j] in flex:
                    straight[r,j]=False
                    if dims[r,j%2]==1:
                        dims[r,j%2]=int(np.clip(np.ceil(1.5*max(surf[r].edges[l].length for l in (j%2,j%2+2))),5,11))
    # Resolve unequal tessellation by constraining the longest edge of each direction.
    for _ in range(len(keys)):
        for c in used:
            (a,i,_),(b,j,_)=c['a'],c['b']
            u,v=keys.index(a),keys.index(b)
            dims[u,i%2]=dims[v,j%2]=max(dims[u,i%2],dims[v,j%2])
    interior={slots[c[tag][0]][4+c[tag][1]] for c in used for tag in ('a','b')}
    outside=t.tensor([k not in interior for k in range(len(q))])
    def mat(u,v):
        out=np.zeros((len(u),20))
        for i,(p,r) in enumerate([(u,1-v),(v,u),(1-u,v),(1-v,1-u)]):
            out[:,5*i:5*i+5]=spline(p)*r[:,None]
        out[:,[1,6,11,16]]-=np.column_stack([(1-u)*(1-v),u*(1-v),u*v,(1-u)*v])
        return out
    blocks=[];faces=[];borders={};n=0;owner=[]
    for r,(w,h) in enumerate(dims):
        u,v=np.meshgrid(np.arange(w+1)/w,np.arange(h+1)/h)
        u,v=u.ravel(),v.ravel()
        A=mat(u,v)
        corner=((u==0)|(u==1))&((v==0)|(v==1))
        u=np.where(u==1,.94,np.where((u==0)&corner,.06,u))
        v=np.where(v==1,.94,np.where((v==0)&corner,.06,v))
        P=mat(u,v)
        blocks.append(np.stack([A,mat(u+.05,v)-P,mat(u,v+.05)-P],1))
        owner.extend([r]*len(u))
        grid=np.arange(n,n+len(u)).reshape(h+1,w+1)
        n+=len(u)
        for i,line in enumerate((grid[0],grid[:,-1],grid[-1,::-1],grid[::-1,0])):
            borders[keys[r],i]=line
        a=grid[:-1,:-1].ravel()
        faces.extend([np.column_stack([a,a+w+1,a+1]),np.column_stack([a+1,a+w+1,a+w+2])])
    tri=t.tensor(np.vstack(faces),dtype=t.long)
    W=t.tensor(np.concatenate(blocks))
    own=t.tensor(owner)
    links=[];sizes=[]
    for c in used:
        (a,i,_),(b,j,_)=c['a'],c['b']
        x,y=borders[a,i],borders[b,j]
        if slots[a][i]!=slots[b][j]:y=y[::-1]
        # Both generated grids must agree. The final XML checker re-evaluates actual sizes.
        if len(x)!=len(y):raise ValueError('Conflicting cell counts')
        links.extend(zip(x,y))
        sizes.extend([max(c['tolerance']*scale,1e-8)]*len(x))
    left,right=t.tensor(links,dtype=t.long).T
    tol=t.tensor(sizes,dtype=t.float64)
    linear_mask=t.tensor(straight.ravel())
    orig_straight=t.tensor([e.straight for s in surf for e in s.edges])
    def model(var):
        ctrl=base+cap*t.tanh(var)
        a,b=ctrl[edges].unbind(1)
        m=ctrl[ids[:,4:].ravel()]
        center=(a+b)*.5
        m=t.where(linear_mask[:,None],center,m)
        path=paths(t.cat([ctrl,m]),edges,len(q))
        path=t.where(linear_mask[:,None,None],t.stack((2*a-b,a,center,b,2*b-a),1),path)
        pts,du,dv=t.bmm(W,path.reshape(-1,20,3)[own]).unbind(1)
        def project(x,M):
            return t.bmm(M[own],x[:,:,None]).squeeze(-1)
        normal=unit(t.linalg.cross(project(dv,inv),project(du,inv)))
        xyz=pts+project(normal,linear)*thick[own,None]
        i,j,k=xyz[tri].unbind(1)
        face=t.linalg.cross(j-i,k-i)
        accum=t.zeros_like(xyz)
        for v in tri.T:accum.index_add_(0,v,face)
        normals=unit(accum)*t.sign(thick[own,None])
        return xyz,normals,ctrl,m,a,b
    start=t.zeros_like(base)
    ref=model(start)[0].detach()
    target=t.tensor(dims,dtype=t.float64)
    def fun(x):
        var=t.tensor(x.reshape(-1,3),requires_grad=True)
        xyz,nrm,ctrl,m,a,b=model(var)
        delta=xyz[left]-xyz[right]
        jump=nrm[left]-nrm[right]
        bend=t.linalg.vector_norm(m-.5*(a+b),dim=1)
        length=(t.linalg.vector_norm(m-a,dim=1)+t.linalg.vector_norm(m-b,dim=1)).reshape(-1,2,2).amax(1)*1.5
        low=t.where(target>5,t.relu(target-1+.002-length),0.)
        high=t.where((target<11)&(target>1),t.relu(length-target+.002),0.)
        fit=((xyz-ref)**2).sum()*.01+((ctrl-base)**2).sum()*.08
        loss=stiffness*fit+rim*((ctrl-base)[outside]**2).sum()+(.08*(delta/tol[:,None])**2).sum()+jump.square().sum()
        loss+=.4*t.relu(t.linalg.vector_norm(jump,dim=1)-.016).square().sum()*10
        loss+=((low+high)**2).sum()*10
        loss+=t.relu(.0103-bend[~orig_straight]).square().sum()*10
        loss.backward()
        return float(loss.detach()),var.grad.numpy().ravel()
    if len(frozen)==len(caps):
        return specs,dict(status='all locked')
    res=minimize(fun,start.numpy().ravel(),jac=True,method='L-BFGS-B',options={'maxiter':steps,'ftol':1e-11})
    if not np.isfinite(res.fun) or not np.isfinite(res.x).all():
        raise ValueError('Non-finite surface proposal')
    xyz,nrm,ctrl,m,_,_=model(t.tensor(res.x.reshape(-1,3)))
    result=dict(specs);issues=[]
    for row,k in enumerate(keys):
        if k in locked:continue
        p=ctrl[ids[row,:4]].numpy()
        mid=m.reshape(-1,4,3)[row].numpy().copy()
        for j,index in enumerate(slots[k][4:]):
            if index in frozen:
                mid[j]=q[index]
        trial=replace(specs[k],nodes=p,mids=mid)
        try:
            s=checked(trial)
            g=sample(trial,scale)
            if g.volume<0:g.invert()
            if not g.is_volume or orientation(g,[s.width,s.height]):issues.append(k)
            result[k]=trial
        except (ValueError,AssertionError):issues.append(k)
    for k in keys:
        if islands[k] in {islands[i] for i in issues}:result[k]=specs[k]
    records={k:dict(spec=asdict(result[k])) for k in keys}
    verified=[seam(records,scale,c) for c in used]
    return result,dict(iterations=int(res.nit),solver_loss=float(res.fun),rejected=issues,
                       failed=sum(r['failed'] for r in verified),joints=verified)



def propose(specs,seams,locked,scale):
    """Relax the shape prior only on failing networks. Leave successful networks untouched."""
    from shared_edges import coupled
    plan=coupled(specs,seams)
    trial,report=candidates(specs,plan,locked,scale,stiffness=1.45,steps=220)
    if not report.get('failed'):return trial,report
    selected=[c for c in plan if c.get('solve') and c.get('design')=='shared']
    original=list(report['joints'])
    for group in sorted({c['solve'] for c,v in zip(selected,original,strict=True) if v['failed']}):
        ix=[i for i,c in enumerate(selected) if c['solve']==group]
        rows=[selected[i] for i in ix]
        retry,detail=candidates(specs,rows,locked,scale,stiffness=.4,steps=230)
        report.setdefault('retried',{})[group]=detail
        if detail.get('failed')!=0 or detail.get('rejected'):continue
        for i,joint in zip(ix,detail['joints'],strict=True):
            report['joints'][i]=joint
            for key in ('a','b'):
                name=selected[i][key][0]
                trial[name]=retry[name]
    report['failed']=sum(j['failed'] for j in report['joints'])
    return trial,report
