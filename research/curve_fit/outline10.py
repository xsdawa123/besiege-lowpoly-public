from tune10 import *

def supports(ref):
    # Sample a mix of coordinate, axial silhouette and general directions.
    t0=np.arange(96)*np.pi/48
    circle=np.stack([np.cos(t0),np.sin(t0),np.zeros(len(t0))],axis=1)
    dirs=t.tensor(np.vstack([np.eye(3),-np.eye(3),circle[1:],np.roll(circle[1:],1,1),
                            np.roll(circle[1:],2,1),tr.creation.icosphere(subdivisions=3).vertices]))
    heights=t.stack([(chunk @ dirs.T).amax(0) for chunk in ref.verts.split(16384)]).amax(0)
    return dirs,heights


if __name__=='__main__':
    ref=Reference(demo())
    directions=supports(ref)
    for tag,val in [('refine',.95),('refine',.35),('even',.9),('cross',.85)]:
        base,f,e,i=load(tag)
        dims=dims_of(base,e,i)
        q=base.copy()
        for strength in [.75,5.]:
            q=solve(ref,base,f,e,i,q,dims,steps=75,weight=strength,reg=.00014,normal=.0035,tail=.44,
                    quadrature=True,support=(*directions,val))
            if np.array_equal(dims_of(q,e,i),dims):break
        evaluate(ref,q,f,e,i,tag+str(round(100*val)))
        print('bounds',assemble(specs(q,f,i)).bounds.round(4).tolist(),flush=True)
