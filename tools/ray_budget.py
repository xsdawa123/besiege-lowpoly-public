# Besiege LowPoly | Copyright (c) 2026 xsd
"""Screen sparse panel proposals by simultaneous per-view union constraints.

These are search masks only. Repeat all winning views after XML decoding.
"""
import numpy as np
import trimesh as tr
from hybridfit.ray import engine


def masks(source,original,options,views):
    """Each option is (panel name, mesh). Ray grids are row-major orthographic."""
    labels=sorted({k for k,_ in options})
    if not labels or set(labels)-set(original):raise ValueError('Need known proposal labels')
    stable=[m for k,m in original.items() if k not in labels]
    fixed=engine(tr.util.concatenate(stable)) if stable else None
    anchor=engine(source)
    sheets=[original[k] for k in labels]+[v for _,v in options]
    trees=[engine(m) for m in sheets]
    owners=np.array([labels.index(k) for k,_ in options])
    for o,d,shape in views:
        h,w=shape
        if min(h,w)<2 or len(o)!=h*w or o.shape!=d.shape or not np.allclose(d,d[0]):
            raise ValueError('Expected parallel grid')
        basis=np.array([o[1]-o[0],o[w]-o[0]])
        if np.linalg.matrix_rank(basis)!=2 or not np.allclose(basis@d[0],0,atol=1.e-8):
            raise ValueError('Invalid image plane')
        inv=np.linalg.pinv(basis)
        cover=fixed.intersects_first(o,d)>=0 if fixed else np.zeros(len(o),bool)
        ref=anchor.intersects_first(o,d)>=0
        sub=[]
        for m,tree in zip(sheets,trees):
            xy=(m.vertices-o[0])@inv
            x0,y0=np.maximum(0,np.floor(xy.min(0)).astype(int)-1)
            x1,y1=np.minimum([w,h],np.ceil(xy.max(0)).astype(int)+2)
            ids=(np.arange(y0,y1)[:,None]*w+np.arange(x0,x1)).ravel()
            ids=ids[~cover[ids]]
            if len(ids):ids=ids[tree.intersects_first(o[ids],d[ids])>=0]
            sub.append(ids)
        mask=cover.copy()
        for ids in sub[:len(labels)]:mask[ids]=True
        target=np.unique(np.concatenate([np.setxor1d(sub[j],sub[i+len(labels)],assume_unique=True)
                                         for i,j in enumerate(owners)]))
        hit=np.array([np.isin(target,a,assume_unique=True) for a in sub]).T
        yield dict(hit=int((mask&ref).sum()),union=int((mask|ref).sum()),ref=ref[target],
                   old=hit[:,:len(labels)],new=hit[:,len(labels):],owner=owners)


def choose(rows,gain,exclude=(),conflicts=()):
    """Mixed integer OR over all nonconstant rays, at most one option per panel."""
    from scipy.optimize import milp,Bounds,LinearConstraint
    from scipy.sparse import coo_matrix
    n=len(gain)
    if not n or not rows or not np.isfinite(gain).all():raise ValueError('No trials or views')
    a=[];b=[];v=[];hi=[]
    def upper(coeff,limit):
        for i,x in coeff.items():
            if x:
                a.append(len(hi));b.append(i);v.append(x)
        hi.append(limit)
    owners=rows[0]['owner']
    def group(k):return np.flatnonzero(owners==k)
    for k in set(owners):upper(dict.fromkeys(group(k),1),1)
    for i in exclude:upper({i:1},0)
    for i,j in conflicts:upper({i:1,j:1},1)
    patterns={}
    for row in rows:
        if not len(row['ref']):continue
        if not np.array_equal(owners,row['owner']) or row['union']<=0:
            raise ValueError('Inconsistent mask')
        coeff={};rhs=0
        for old,new,ref in zip(row['old'],row['new'],row['ref'],strict=True):
            # Union of selected options plus every unmodified original.
            key=(tuple(np.flatnonzero(old)),tuple(np.flatnonzero(new)))
            if key not in patterns:
                y=patterns[key]=n+len(patterns)
                for i in key[1]:upper({i:1,y:-1},0)
                union={y:1}
                for i in key[1]:union[i]=-1
                for k in key[0]:
                    lower={y:-1}
                    for i in group(k):
                        lower[i]=-1
                        union[i]=union.get(i,0)+1
                    upper(lower,-1)
                upper(union,len(key[0]))
            y=patterns[key]
            weight=-row['union'] if ref else row['hit']
            coeff[y]=coeff.get(y,0)+weight
            if key[0]:rhs+=weight
        upper(coeff,rhs)
    width=n+len(patterns)
    mat=coo_matrix((v,(a,b)),shape=(len(hi),width)).tocsc()
    r=milp(np.r_[-np.asarray(gain),np.zeros(width-n)],integrality=np.ones(width),
           bounds=Bounds(0.,1.),constraints=LinearConstraint(mat,-np.inf,np.array(hi)),
           options={'time_limit':30.,'mip_rel_gap':0.})
    if r.x is None:raise ValueError('No verified mask selection')
    ids=np.flatnonzero(r.x[:n]>.5)
    for row in rows:
        if not len(row['ref']):continue
        old=row['old'];ref=row['ref']
        now=old.copy()
        now[:,owners[ids]]=row['new'][:,ids]
        change=now.any(1).astype(int)-old.any(1)
        if int(change[ref].sum())*row['union']<int(change[~ref].sum())*row['hit']:
            raise ValueError('Mask regression')
    return ids.tolist()
