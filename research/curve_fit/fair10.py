from outline10 import *
if __name__=='__main__':
    ref=Reference(demo())
    directions=supports(ref)
    for tag,val in [('refine',.012),('even',.028),('turn',.05),('cross',.024)]:
        base,f,e,i=load(tag)
        dims=dims_of(base,e,i)
        q=base.copy()
        for strength in [.4,3.,10.]:
            q=solve(ref,base,f,e,i,q,dims,steps=80,weight=strength,reg=.00009,normal=.003,tail=.38,
                    quadrature=True,support=(*directions,.85),smooth=val)
            if np.array_equal(dims_of(q,e,i),dims):break
        evaluate(ref,q,f,e,i,tag+'fair')
        print('bounds',assemble(specs(q,f,i)).bounds.round(4).tolist(),flush=True)
