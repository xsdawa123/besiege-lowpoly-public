from ten import *


def layout(x,y,z0,z1):
    return np.array([[x,y],[x,y]]+[[x,z0],[y,z0]]*2+[[x,z1],[y,z1]]*2)


def load(tag):
    data=np.load(outdir/(tag+'.npz'))
    return [data[k] for k in ['q','faces','edges','ids']]


def fit(ref,tag,counts,iters=60):
    base,f,e,i=load(tag)
    q=base.copy()
    dims=layout(*counts)
    for strength in [.055,.48,4.]:
        q=solve(ref,base,f,e,i,q,dims,steps=iters,weight=strength,reg=.0003,normal=.004,tail=.32)
        if strength>.1 and np.array_equal(dims_of(q,e,i),dims):
            break
    evaluate(ref,q,f,e,i,tag+'_'+''.join(map(str,counts)))
    print('match',np.array_equal(dims_of(q,e,i),dims),flush=True)


if __name__=='__main__':
    ref=Reference(demo())
    for tag,counts in [('a2_0',[7,6,6,6]),('a2_45',[7,7,7,7]),('a2_20',[7,6,6,6]),
                       ('a2_-20',[7,6,6,6]),('a2_45',[6,7,7,7]),('a2_0',[7,6,7,7])]:
        fit(ref,tag,counts)
