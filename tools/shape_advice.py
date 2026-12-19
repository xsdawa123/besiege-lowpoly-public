# Besiege LowPoly | Copyright (c) 2026 xsd
"""Read-only source hints and measured trade-offs. Does not create control points."""
from pathlib import Path
from collections import Counter
import argparse
import numpy as np
from scipy.sparse import csr_matrix
from hybridfit.codec import dump, load
from parts import digest


def local(points):
    """Quadratic fit in a local tangent frame. Use dimensionless bending to classify."""
    if len(points)<7:
        return dict(kind='uncertain')
    p=points-points.mean(0)
    _,s,axes=np.linalg.svd(p,full_matrices=False)
    if s[1]<.025*s[0] or s[0]<=0:
        return dict(kind='uncertain')
    r=np.linalg.norm(p,axis=1).max()
    x,y,z=(p@axes.T/r).T
    A=np.c_[x*x/2,x*y,y*y/2,x,y,np.ones(len(p))]
    coef,_,rank,_=np.linalg.lstsq(A,z,rcond=1.e-6)
    a,b,c,d,e,_=coef
    residual=np.sqrt(np.mean((A@coef-z)**2))
    if rank!=6 or residual>.025:
        return dict(kind='uncertain')
    tangent=axes[:2]+np.outer([d,e],axes[2])
    from scipy.linalg import eigh
    val,v=eigh(np.array([[a,b],[b,c]])/np.sqrt(1+d*d+e*e),tangent@tangent.T)
    order=np.argsort(abs(val))
    low,high=abs(val[order])
    kind=('plane' if high<.035 else 'strip' if low<max(.035,.18*high) else
          'dome' if val.prod()>0 else 'saddle')
    return dict(kind=kind,bend=val[order],radius=r,curvature=val[order]/r,
                directions=v[:,order].T@tangent,residual=residual)


def advise(root, dest, samples=4096):
    src=root/'input/mesh.npz'
    inv=root/'inventory'
    info=load(inv/'inventory.json')
    if digest(src)!=info['source'] or digest(inv/'faces.npz')!=info['mapping']:
        raise ValueError('Stale inventory')
    if samples<1:
        raise ValueError('Invalid sample size')
    raw=np.load(src)
    f=raw['f']
    v=raw['v']
    tri=v[f]
    N=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    w=np.linalg.norm(N,axis=1)
    N=N/np.where(w>0,w,1)[:,None]
    faces=np.load(inv/'faces.npz')
    cnt=faces['count']
    idx=np.r_[0,cnt.cumsum()[:-1]]
    group=faces['group']
    i=idx[cnt==2]
    incidence=faces['incidence']
    a,b=incidence[i],incidence[i+1]
    cosine=np.einsum('ij,ij->i',N[a],N[b])
    smooth=(cosine>=np.cos(np.deg2rad(info['angle']))) & (group[a]==group[b]) & (a!=b)
    # Even if two faces touch in space, never grow across a sharp edge, ambiguous
    # link or source group. Keep the rejected edge IDs in inventory coordinates.
    ii,jj=a[smooth],b[smooth]
    graph=csr_matrix((np.ones(2*len(ii),bool),(np.r_[ii,jj],np.r_[jj,ii])),shape=(len(f),len(f)))
    rng=np.random.default_rng(21)
    ok=np.flatnonzero(w>0)
    first=np.zeros(group.max()+1)
    np.maximum.at(first,group,w)
    largest=np.flatnonzero((w==first[group])&(w>0))
    anchor=largest[np.unique(group[largest],return_index=True)[1]]
    draws=rng.choice(ok,size=min(len(ok),samples),replace=False,p=w[ok].astype(float)/w[ok].astype(float).sum())
    output=[]
    for seed in np.union1d(anchor,draws):
        seen={int(seed)}
        fringe=seen
        for _ in range(4):
            fringe={int(j) for k in fringe for j in graph.indices[graph.indptr[k]:graph.indptr[k+1]]}-seen
            seen.update(fringe)
            if not fringe or len(seen)>=25:
                break
        points=np.unique(tri[sorted(seen)].reshape(-1,3),axis=0)
        fit=local(points)
        output.append(dict(face=int(seed),group=int(group[seed]),center=tri[seed].mean(0),**fit))
    dest.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(dest/'boundaries.npz',open_edges=np.flatnonzero(cnt==1),
                        ambiguous=np.flatnonzero(cnt>2),protected=np.flatnonzero(cnt==2)[~smooth])
    dump(dest/'advice.json',dict(source=info['source'],angle=info['angle'],
                                 counts=dict(Counter(t['kind'] for t in output)),samples=output))
    print(Counter(t['kind'] for t in output))


def trade(before,after):
    """A local gain is a hypothesis until the full assembly and held-out views agree."""
    for k in ('seed','pixels','source','geometry_hash','limits'):
        if before[k]!=after[k]:
            raise ValueError('Different measurement settings: '+k)
    if (before['input_hashes'][3:]!=after['input_hashes'][3:] or
            before['regions'].keys()!=after['regions'].keys() or
            not all(q.get('status') in ('checked','review') for q in (before,after))):
        raise ValueError('Incompatible protocols or unfinished evaluation')
    rows=[]
    for key,src in before['regions'].items():
        dst=after['regions'][key]
        if not np.allclose([v['eye'] for v in src['views']],[v['eye'] for v in dst['views']]):
            raise ValueError('Changed camera')
        delta=len(dst['skins'])-len(src['skins'])
        gain=dst['iou']-src['iou']
        distance=src['mean']-dst['mean']
        deltas=np.array([b['iou']-a['iou'] for a,b in zip(src['views'],dst['views'],strict=True)])
        worst=int(deltas.argmin())
        rows.append(dict(region=key,added=delta,iou_gain=gain,distance_gain=distance,
                         worst_view=worst,worst_eye=src['views'][worst]['eye'],
                         worst_view_change=float(deltas[worst]),
                         lost_views=int((deltas<0).sum()),
                         iou_per_added=gain/delta if delta>0 else None,
                         distance_per_added=distance/delta if delta>0 else None,
                         loss_per_saved=-gain/(-delta) if delta<0 else None))
    # A pre-existing flag can conceal a further regression in a single component.
    # Report even tiny changes as prompts for a matched, higher-resolution replay.
    regressions=[r['region'] for r in rows if r['iou_gain']<0 or r['worst_view_change']<0]
    return dict(before=before['count'],after=after['count'],flags=after['flags'],
                recheck=regressions,
                introduced=sorted(set(after['flags'])-set(before['flags'])),
                resolved=sorted(set(before['flags'])-set(after['flags'])),rows=rows)


def replay_check(guards, previous):
    """Require every historical protocol/seed/density and a new seed per partition."""
    from contour_guard import losses
    if not guards or not previous:
        raise ValueError('Missing contour reports for replay')
    def key(row):
        return tuple(row['protocol']), row['seed'], row['pixels'], row['pairs'], row.get('fan',0)
    old, current = {}, {}
    for batch, output in ((previous, old), (guards, current)):
        for row in batch:
            losses(row)
            if row['source'] != guards[0]['source'] or row['before'] != guards[0]['before']:
                raise ValueError('Replay needs the same geometry and baseline')
            output[key(row)] = row
    if old.keys()-current.keys():
        raise ValueError('Missing prior directions or changed resolution')
    for k, ref in old.items():
        new = current[k]
        for name, record in ref['regions'].items():
            row = new['regions'][name]
            if record['members'] != row['members']:
                raise ValueError('Changed region membership')
            if record['identical'] or row['identical']:
                continue
            if [list(v['eye']) for v in record['views']] != [list(v['eye']) for v in row['views']]:
                raise ValueError('Replay directions changed')
    seen = {k[1] for k in old}
    fresh = {k[0] for k in current if k[1] not in seen}
    if fresh != {k[0] for k in current}:
        raise ValueError('Missing independent contour seed for a partition')
    return dict(replayed=len(old), added=len(current.keys()-old.keys()))


def review(reports, guards=(), previous=(), walls=None, repair=False):
    if repair and (not guards or not previous or walls is None):
        raise ValueError('A repair requires historical, current and wall evidence')
    # Only a complete set can be summarized. Rebuilt XML has new GUIDs, so
    # the panels, overview and holdout must all come from one frozen draft.
    if len(reports)<3:
        raise ValueError('Need assembly, details and fresh holdout')
    base=reports[0]
    if guards and 'save' in base:
        raise ValueError('Preview guards cannot certify a game save')
    for r in reports:
        if (r.get('workflow',5)!=base.get('workflow',5) or r.get('comparison')!=base.get('comparison')
            or r.get('save',{}).get('sha256')!=base.get('save',{}).get('sha256')
            or (r.get('comparison')=='revision' and r['additional_hashes'][:3]!=base['additional_hashes'][:3])):
            raise ValueError('Mixed revision or game save evidence')
        if (r.get('status') not in ('checked','review') or
                r['input_hashes'][:3]!=base['input_hashes'][:3] or
                any(r[k]!=base[k] for k in ('limits','source','geometry_hash','count'))):
            raise ValueError('Incompatible or unfinished audits')
    partitions={tuple(r['input_hashes'][3:]) for r in reports}
    if len(partitions)<2 or len({r['input_hashes'][4] for r in reports})<2:
        raise ValueError('Missing second partition')
    primary={r['seed'] for r in reports if r['input_hashes'][3:]==base['input_hashes'][3:]}
    if len(primary)<2:
        raise ValueError('Missing independent view seed')
    rows=[dict(seed=r['seed'],pixels=r['pixels'],protocol=r['input_hashes'][3:],
               flags=r['flags'],unregistered=r.get('unchecked',[]),iou=r['regions']['all']['iou'],
               surface_distance=r['regions']['all']['mean']) for r in reports]
    result = dict(status='review' if any(r['flags'] or r['status']=='review' for r in reports) else 'checked',
                  model=base['input_hashes'][2], count=base['count'], source=base['source'], reports=rows)
    if base.get('comparison') in ('revision','save_vs_preview'):
        from contour_guard import difference
        result['direction_losses'] = []
        for r in reports:
            for region, data in r['regions'].items():
                if not data.get('views'):
                    raise ValueError('Missing paired views for '+region)
                for view in data['views']:
                    change = difference(view['before'],view['after'])
                    if change < 0:
                        result['direction_losses'].append(dict(seed=r['seed'],region=region,
                                                               eye=view['eye'],change=change))
        if result['direction_losses']:
            result['status'] = 'reject'
    if guards:
        from contour_guard import losses
        covered = set()
        result['guards'] = []
        for item in guards:
            protocol = tuple(item['protocol'])
            matching = [r for r in reports if tuple(r['input_hashes'][3:]) == protocol]
            if (not matching or item['after'] != base['input_hashes'][:3]
                    or item['source'] != base['geometry_hash']
                    or set(item['coverage']) != set(matching[0]['regions'])
                    or item['before'] != guards[0]['before']):
                raise ValueError('Contour guard belongs to another revision or protocol')
            failed = losses(item)
            if failed:
                result['status'] = 'reject'
            covered.add(protocol)
            result['guards'].append(dict(seed=item['seed'], protocol=protocol, before=item['before'],
                                         pixels=item['pixels'], pairs=item['pairs'], fan=item.get('fan',0), losses=failed))
        if covered != partitions:
            raise ValueError('Missing contour guard for a partition')
    if previous:
        result['replay'] = replay_check(guards, previous)
        if repair:
            known = {r['seed'] for r in previous}
            fans = {tuple(r['protocol']) for r in guards
                    if r['seed'] not in known and r.get('fan',0) > 0}
            if fans != partitions:
                raise ValueError('Need fresh near-axis views in every partition')
    if walls is not None:
        from rim_visibility import joins
        if not guards or walls['hashes'] != guards[0]['before'][:2]+guards[0]['after'][:2]:
            raise ValueError('Wall evidence belongs to a different revision')
        checks = joins(walls, {k:v['edges'] for k,v in walls['joins'].items()})
        result['joins'] = checks
        # A shared crease may be intentional. Register only continuous joins.
        if (any(walls[tag]['unmapped'] for tag in ('before','after'))
                or any(v['increased'] for v in checks.values())):
            result['status'] = 'reject'
        elif result['status'] == 'checked' and any(v['after'] > 0 for v in checks.values()):
            result['status'] = 'review'
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    tasks=parser.add_subparsers(dest='action',required=True)
    p=tasks.add_parser('scan')
    p.add_argument('project',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--samples',type=int,default=4096)
    p=tasks.add_parser('trade')
    for name in ('before','after','result'):
        p.add_argument(name,type=Path)
    p=tasks.add_parser('review')
    p.add_argument('result',type=Path)
    p.add_argument('reports',nargs='+',type=Path)
    p.add_argument('--guards', nargs='+', type=Path)
    p.add_argument('--repair', action='store_true', help='Require replay, new near-axis views and wall evidence')
    p.add_argument('--previous', nargs='+', type=Path)
    p.add_argument('--walls', type=Path)
    args=parser.parse_args()
    if args.action=='scan':
        advise(args.project,args.folder,args.samples)
    else:
        if args.result.exists():
            parser.error('Use a fresh report path')
        if args.action=='trade':
            comparison=trade(load(args.before),load(args.after))
            dump(args.result,comparison)
            if comparison['recheck']:
                print('Recheck matched views for',', '.join(comparison['recheck']))
                raise SystemExit(2)
        else:
            result=review([load(path) for path in args.reports], [load(p) for p in args.guards or ()],
                          [load(p) for p in args.previous or ()], load(args.walls) if args.walls else None, args.repair)
            dump(args.result,result)
            print(result['status'])
            if result['status']!='checked':
                raise SystemExit(2)
