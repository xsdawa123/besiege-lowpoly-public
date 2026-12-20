# Besiege LowPoly | Copyright (c) 2026 xsd
"""Preserve exact mid-surface incidences, including sharp joins. No proximity welds."""
from collections import defaultdict
from dataclasses import replace
import numpy as np


def network(specs):
    edges=defaultdict(list)
    for k,s in specs.items():
        n=len(s.nodes)
        for i,p in enumerate(s.mids):
            a,b=map(tuple,(s.nodes[i],s.nodes[(i+1)%n]))
            if a==b:continue
            edges[(*sorted((a,b)),tuple(p))].append((k,i))
    return [sorted(e) for e in edges.values() if len(e)>1]


def broken(before,after):
    if set(before)!=set(after):raise ValueError('Panel inventory changed')
    lookup={p:j for j,e in enumerate(network(after)) for p in e}
    return [e for e in network(before) if any(p not in lookup for p in e) or
            len({lookup[p] for p in e})!=1]


def propagate(before,after,drivers,followers):
    """Carry driver points along previously equal edges on explicitly allowed sheets only."""
    from hybridfit.codec import checked,sample
    from flowlines import orientation
    if not drivers.isdisjoint(followers) or (drivers|followers)-set(before):
        raise ValueError('Invalid propagation groups')
    roots={}
    def root(p):
        roots.setdefault(p,p)
        while roots[p]!=p:
            roots[p]=roots[roots[p]]
            p=roots[p]
        return p
    for e in network(before):
        mapping={}
        for k,i in e:
            v=before[k]
            n=len(v.nodes)
            points=np.vstack((v.nodes,v.mids))
            for j in (i,n+i,(i+1)%n):
                p=(k,j)
                other=mapping.setdefault((j>=n,tuple(points[j])),p)
                roots[root(p)]=root(other)
    clusters=defaultdict(list)
    for p in roots:clusters[root(p)].append(p)
    updates={}
    forced=set()
    for c in clusters.values():
        pins=[(k,j) for k,j in c if k not in followers]
        if not pins:continue
        vals=[np.vstack((after[k].nodes,after[k].mids))[j] for k,j in pins]
        if any(not np.array_equal(x,vals[0]) for x in vals[1:]):
            raise ValueError('Conflicting fixed edge, joint solve required '+str(pins))
        for k,i in c:
            if k in followers:
                forced.add((k,i))
                updates.setdefault(k,np.vstack((after[k].nodes,after[k].mids)).astype(float))[i]=vals[0]
    out=dict(after)
    for k,v in updates.items():
        s=out[k]
        if len(s.nodes)!=4 or s.mask:raise ValueError('Unsupported follower '+k)
        # Reusing a fixed unshared mid-control after its end moved can invert a thin return.
        delta=v[:4]-s.nodes
        for i in range(4):
            if (k,4+i) not in forced:
                v[4+i]+=.5*(delta[i]+delta[(i+1)%4])
        out[k]=replace(s,nodes=v[:4],mids=v[4:])
        sheet=checked(out[k])
        mesh=sample(out[k])
        if mesh.volume<0:mesh.invert()
        if not mesh.is_volume or orientation(mesh,[sheet.width,sheet.height]):
            raise ValueError('Fold or invalid return on follower '+k)
    if broken(before,out):raise ValueError('Lost shared edges')
    return out


def contract(records,proposal):
    from hybridfit.codec import Spec
    def unpack(items):return {k:Spec(**v['spec']) for k,v in items.items()}
    base=unpack(records)
    out=unpack(proposal)
    return dict(total=len(network(base)),lost=broken(base,out))


def coupled(specs,seams):
    """Share position variables at exact common edges. Only declared seams get a tangent loss."""
    groups={c[side][0]:c['solve'] for c in seams if c.get('solve') and c.get('design')=='shared'
            for side in ('a','b')}
    for edge in network(specs):
        touching={groups[k] for k,_ in edge if k in groups}
        if len(touching)<2:continue
        common=min(touching)
        for k,v in groups.items():
            if v in touching:groups[k]=common
    return [dict(c,solve=groups[c['a'][0]]) if c.get('solve') and c.get('design')=='shared' else c
            for c in seams]


def unapproved(lost,cfg,mode):
    # Offset wrapping is only defined on the edges with independent exterior checks.
    allowed={frozenset(tuple(item[s][:2]) for s in ('a','b')) for item in cfg.get('seams',[])
             if mode=='wrap' and item.get('solve')}
    return [edge for edge in lost if frozenset(edge) not in allowed]
