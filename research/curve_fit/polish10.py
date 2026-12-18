from tune10 import *


def reorient(ref,q,f,ids):
    # Cyclically re-indexing a face changes the diagonal Besiege will use.
    costs=[]
    for roll in (0,-1):
        options=specs(q,np.roll(f,roll,1),np.roll(ids,roll,1))
        row=[]
        for sp in options:
            s=Surface(sp)
            p,tt=s.mesh()
            k=2*(s.width+1)*(s.height+1)
            tri=p[tt[:4*s.width*s.height].reshape(-1,4,3)[:,2:].reshape(-1,3)]
            c=t.tensor(tri.mean(1),dtype=t.float64)
            d,n=ref.distances(c)
            nor=normalized(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]))
            row.append(float((d.square()+.006*(n-t.tensor(nor)).square().sum(1)).mean()))
        costs.append(row)
    flip=(np.array(costs[1])<np.array(costs[0]))[:,None]
    return [np.where(flip,np.roll(v,-1,1),v) for v in (f,ids)]


def polish(ref,src,tag,tail=.45,flip=True,normal=.003):
    q,f,e,i=load(src)
    if flip:
        f,i=reorient(ref,q,f,i)
    dims=dims_of(q,e,i)
    base=q.copy()
    for strength in [.22,1.2,6.]:
        q=solve(ref,base,f,e,i,q,dims,steps=80,weight=strength,reg=.000075,normal=normal,
                tail=tail,quadrature=True)
        if np.array_equal(dims_of(q,e,i),dims):
            break
    evaluate(ref,q,f,e,i,tag)


if __name__=='__main__':
    ref=Reference(demo())
    polish(ref,'a2_45_7777','turn')
    polish(ref,'a2_45_7777','orig',flip=False)
    polish(ref,'a2_0_7677','cross')
    polish(ref,'turn','refine',tail=.19)
    polish(ref,'turn','even',tail=1.,normal=.006)
