"""Optimize splits in a measured chart. Units along x,z here are original source units."""
from experiment import *

def candidates(mesh,axis,steps,margin):
    xmin,xmax=.39-margin,.75+margin
    zmin,zmax=.36-margin,.88+margin
    layout=[]
    pairs=list(itertools.combinations(range(steps+1),2))
    for a,b in pairs:
        x0,x1=(xmin,xmax) if axis else np.linspace(xmin,xmax,steps+1)[[a,b]]
        z0,z1=np.linspace(zmin,zmax,steps+1)[[a,b]] if axis else (zmin,zmax)
        layout.append([[x0,0,z0],[x1,0,z0],[x1,0,z1],[x0,0,z1]])
    q=np.array(layout)
    coords=np.concatenate([q,(q+np.roll(q,-1,axis=1))/2],axis=1)
    values,inverse=np.unique(coords.reshape(-1,3).round(12),axis=0,return_inverse=True)
    proj=project(mesh,*rays(mesh,values,True))[inverse].reshape(-1,8,3)
    return dict(zip(pairs,zip(panels((proj[:,:4],proj[:,4:]),0),panels((proj[:,:4],proj[:,4:]),1))))


def plan(mesh,axis,steps,maximum,margin,allow_curves):
    # The fitting grid differs from the independent random test rays.
    u=(np.arange(steps*4)+.5)/(steps*4)
    x,z=np.meshgrid(.39-margin+u*(.36+2*margin),.36-margin+u*(.52+2*margin))
    coord=np.c_[x.ravel(),np.zeros(x.size),z.ravel()]
    origins,dirs=rays(mesh,coord,True)
    truth,idx,_=cast(RayMeshIntersector(mesh),origins,dirs)
    assert len(idx)==len(coord)
    index=np.broadcast_to(np.arange(len(u))//4,x.shape)
    index=(index.T if axis else index).ravel()
    costs={}
    for (a,b),options in candidates(mesh,axis,steps,margin).items():
        mask=(index>=a)&(index<b)
        best=np.inf
        for mode,sp in enumerate(options[:2 if allow_curves else 1]):
            p,idx,_=cast(RayMeshIntersector(assemble([sp])),origins[mask],dirs[mask])
            sq=(p[:,1]-truth[mask,1])**2
            score=float(np.nan_to_num(sq,nan=.5**2).sum())
            if score<best:
                costs[a,b]=(score,mode,sp)
                best=score
    table={(0,0):(0,[])}
    for k in range(1,maximum+1):
        for b in range(k,steps+1):
            opts=[]
            for a in range(k-1,b):
                if (k-1,a) not in table:
                    continue
                prev,records=table[k-1,a]
                cost,mode,sp=costs[a,b]
                opts.append((prev+cost,records+[(a,b,mode,sp)]))
            table[k,b]=min(opts,key=lambda t:t[0])
    return [table[k,steps] for k in range(1,maximum+1)]


if __name__=='__main__':
    mesh=sahara()
    score=audit(mesh,True,count=50000)
    rows=[]
    for allow_curves in [False,True]:
        layouts=[plan(mesh,axis,12,6,.004,allow_curves) for axis in [0,1]]
        for k,plans in enumerate(zip(*layouts),1):
            axis=min(range(2),key=lambda i:plans[i][0])
            _,records=plans[axis]
            specs=[r[3] for r in records]
            row=dict(allow_curves=allow_curves,count=k,axis='xz'[axis],
                     cuts=[r[:3] for r in records],**score(assemble(specs)))
            rows.append(row)
            print(row,flush=True)
            if k==4:
                data=[dict(nodes=s.nodes.tolist(),mids=s.mids.tolist(),scale=s.scale,pos=s.pos,
                           thickness=s.thickness) for s in specs]
                (HERE/'results'/('curved.json' if allow_curves else 'straight.json')).write_text(json.dumps(data,indent=2))
    (HERE/'results'/'strips.json').write_text(json.dumps(rows,indent=2))
