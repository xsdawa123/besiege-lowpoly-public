from seamfit import *

def rings(ref,deg=0,parity=0):
    # six sides in two rings and two hexagonal ends, each covered by 3 quads
    dirs=[]
    ang=np.arange(6)*np.pi/3+np.radians(deg)
    for z in [-1.0,0,1.0]:
        dirs.extend(np.stack([np.cos(ang),np.sin(ang),np.full(6,z)],1))
    dirs.extend([[0,0,-1],[0,0,1]])
    faces=[]
    types=[]
    for k in range(2):
        for j in range(6):
            a=j+6*k
            b=(j+1)%6+6*k
            faces.append([a,b,b+6,a+6])
            types.append([j%2,2])
    for k in range(2):
        for j in range(3):
            a=2*j+(k if parity&2 else 0)
            face=[18+k]+[(a+l)%6+12*k for l in range(3)]
            faces.append(face if k else [face[0],face[3],face[2],face[1]])
            types.append([0,0])
    f=np.array(faces)
    if parity&1:
        f[::2]=np.roll(f[::2],1,1)
    e,ids=np.unique(np.sort(np.stack([f,np.roll(f,-1,axis=1)],axis=-1).reshape(-1,2),axis=1),axis=0,return_inverse=True)
    ids=ids.reshape(-1,4)
    d=np.array(dirs)
    base=project(ref.mesh,*rays(ref.mesh,np.vstack([d,d[e].mean(1)]),False))
    return base,f,e,ids

if __name__=='__main__':
    ref=reference()
    for deg,parity in [(0,1),(30,0),(0,0),(30,3)]:
        base,f,e,i=rings(ref,deg,parity)
        dims=np.array([[5,7]]*12+[[5,5]]*6)
        if parity&1:dims[::2]=dims[::2,::-1]
        q=run(ref,base,f,e,i,dims,.0006,steps=105,seam=.015,constraint=.05)
        optimize(ref,(q,f,e,i),dims,.0006,.23,'g18_'+str(deg)+'_'+str(parity),steps=105)
