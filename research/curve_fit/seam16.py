from seamfit import *

def cube(ref,deg=0,ratios=(1,1,1.18),parity=0):
    # Two by one by two cuboid. Each pair of neighbouring charts reuses a boundary.
    dims=np.array([2,1,2])
    faces=[]
    keys=[]
    for k,sign in itertools.product(range(3),[-1,1]):
        u=(k+1)%3
        v=(k+2)%3
        for i,j in itertools.product(range(dims[u]),range(dims[v])):
            p=np.zeros((4,3))
            p[:,k]=sign
            p[:,u]=np.linspace(-1,1,dims[u]+1)[[i,i+1,i+1,i]]
            p[:,v]=np.linspace(-1,1,dims[v]+1)[[j,j,j+1,j+1]]
            p=p[::sign]
            a,b=u,v
            if (i+j+k+(sign==1)+parity)%2:
                p=np.roll(p,1,0)
                a,b=v,u
            faces.append(p)
            keys.append([a,b])
    vtx,f=np.unique(np.array(faces).reshape(-1,3),axis=0,return_inverse=True)
    f=f.reshape(-1,4)
    e,ids=np.unique(np.sort(np.stack([f,np.roll(f,-1,axis=1)],axis=-1).reshape(-1,2),axis=1),axis=0,return_inverse=True)
    ids=ids.reshape(-1,4)
    dirs=np.vstack([vtx,vtx[e].mean(1)])*ratios
    dirs=dirs@Rotation.from_euler('z',deg,degrees=True).as_matrix().T
    base=project(ref.mesh,*rays(ref.mesh,dirs,False))
    assert len(f)==16
    return (base,f,e,ids),np.array(keys)

def init16(ref,degree,parity):
    design,keys=cube(ref,degree,parity=parity)
    base,f,e,i=design
    q=run(ref,*design,np.full((16,2),6),.002,constraint=0,steps=120,seam=.006,reg=.0007)
    spans=np.linalg.norm(q[e]-q[len(base)-len(e):,None],axis=2).sum(1)
    lens=np.maximum(spans[i[:,:2]],spans[i[:,2:]])
    guess=[int(np.median(np.clip(np.ceil(lens[keys==k]*1.5),5,11))) for k in range(3)]
    print(degree,parity,'counts',guess,'lengths',[np.round(lens[keys==k],2).tolist() for k in range(3)],flush=True)
    return (q,f,e,i),keys,guess

if __name__=='__main__':
    ref=reference()
    for deg,parity in [(0,0),(0,1),(35,0),(60,1)]:
        design,keys,guess=init16(ref,deg,parity)
        tag='g16_'+str(deg)+'_'+str(parity)
        np.savez(dest/(tag+'init.npz'),q=design[0],faces=design[1],edges=design[2],ids=design[3],keys=keys)
        optimize(ref,design,np.array(guess)[keys],.0015,.115,tag,steps=85)
