"""Inspect a car shell using thick triangle intersections and surface normals."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from skin import Surface, read_bsg, validate
from preview import unit

def pierces(t,p):
    # Three edges of p against the triangle t. Coplanar-only contacts may be missed.
    a=t[:,0,None]
    b,c=t[:,1,None]-a,t[:,2,None]-a
    n=np.cross(b,c)
    d=p-a
    def dot(x,y):
        return (x*y).sum(-1)
    dist=dot(d,n)
    den=dist-np.roll(dist,-1,1)
    with np.errstate(invalid='ignore',divide='ignore'):
        u=dist/den
        q=d+(np.roll(d,-1,axis=1)-d)*u[:,:,None]
        s=dot(np.cross(q,c),n)/dot(n,n)
        r=dot(np.cross(b,q),n)/dot(n,n)
    return ((u>=-1.e-5)&(u<=1.00001)&(s>=-1.e-5)&(r>=-1.e-5)&(s+r<=1.00001)).any()

def touches(first,second):
    a,x,y,lo,hi=first
    b,v,w,left,right=second
    ia=np.flatnonzero(((x<=right)&(y>=left)).all(1))
    ib=np.flatnonzero(((v<=hi)&(w>=lo)).all(1))
    for ix in range(0,len(ia),100):
        sl=ia[ix:ix+100]
        r,c=np.where(((x[sl,None]<=w[ib])&(y[sl,None]>=v[ib])).all(2))
        if len(c):
            t,p=a[sl[r]],b[ib[c]]
            if pierces(t,p) or pierces(p,t):
                return True
    return False

def normal_score(s,xyz,faces):
    n=s.grid()[1].reshape(-1,3)
    outer=faces[:4*s.width*s.height]
    t=xyz[outer]
    tn=unit(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]))
    vn=unit(np.vstack([n,-n])[outer].mean(1))
    dot=(tn*vn).sum(1).reshape(s.height,s.width,4)
    if not s.quad:
        dot[0,:,[0,2]]=1   # collapsed edge at triangle apex
    return float(min(np.linalg.norm(n,axis=1).min(),dot.min()))

def cover_check(path,sha256,manifest=None):
    """Check the actual ID73 scale, pair count and shared rib from a matching manifest."""
    manifest=Path(manifest) if manifest is not None else Path(path).with_suffix('.parts.json')
    if not manifest.exists():return {'ok':False,'issues':['Missing .parts.json']}
    data=json.loads(manifest.read_text(encoding='utf-8-sig'))
    rows=data.get('index',[])
    blocks=[b for b in ET.parse(path).iter('Block') if b.get('id')=='73']
    if (sha256!=data.get('sha256') or len(rows)!=len(blocks) or
        any(b.get('guid')!=r.get('guid') or 'group' not in r for b,r in zip(blocks,rows))):
        return {'ok':False,'issues':['Stale or incompatible .parts.json']}
    issues=[]
    edges={}
    centres={}
    tires=[]
    liners=[]
    blacks=[]
    for i,((_,spec),b,r) in enumerate(zip(read_bsg(path),blocks,rows)):
        fields={x.get('key'):x for x in b.find('Data')}
        backing=r['paint']=='backing'
        tiny=all(x==1e-6 for x in spec.scale)
        if tiny!=backing or (backing and any(float(ch.text)!=0 for ch in fields['bmt-hue'])):
            issues.append(f'Check scale or black color at #{i}')
        if backing:blacks.append(i)
        if r['group']=='floor':issues.append(f'Full floor panel #{i}')
        if r['group'] not in ('wheel_cover','wheels'):continue
        xyz=Surface(spec).mesh()[0]
        centres[i]=(xyz.min(0)+xyz.max(0))/2
        if r['group']=='wheels':
            tires.append(i)
        else:
            liners.append(i)
            edges[i]=set(fields['edges'].text.split('|'))
            if not backing or len(edges[i])!=4:issues.append(f'Expected black quad at #{i}')
    pairs={i:[] for i in tires}
    if not tires:issues.append('No wheels group')
    for i in liners:
        if tires:pairs[min(tires,key=lambda j:np.linalg.norm(centres[j]-centres[i]))].append(i)
    for k,pair in pairs.items():
        if len(pair)!=2 or len(edges[pair[0]] & edges[pair[1]])!=1:
            issues.append(f'Check two covers and shared edge near wheel #{k}')
    return dict(ok=not issues,issues=issues,backing_count=len(blacks),wheel_pairs=pairs)

def audit(path,budget,check_covers=False,*,seal_dir=None,seal_width=1920,manifest=None):
    report=validate(path,budget)
    if check_covers:report['covers']=cover_check(path,report['sha256'],manifest)
    bounds=[]
    suspects=[]
    for idx,(guid,spec) in enumerate(read_bsg(path)):
        s=Surface(spec)
        xyz,f=s.mesh()
        score=normal_score(s,xyz,f)
        if score<=0 or not np.isfinite(score):
            suspects.append(dict(index=idx,guid=guid,score=score))
        t=xyz[f].astype(float)
        bounds.append((t,t.min(1),t.max(1),t.min((0,1)),t.max((0,1))))
    lo=np.array([item[3] for item in bounds])
    hi=np.array([item[4] for item in bounds])
    links={k:set() for k in range(len(bounds))}
    for i,item in enumerate(bounds):
        for j in np.flatnonzero(((hi[:i]>=lo[i])&(lo[:i]<=hi[i])).all(1)).tolist():
            if touches(item,bounds[j]):
                links[i].add(j)
                links[j].add(i)
    groups=[]
    while links:
        todo=[next(iter(links))]
        seen=set(todo)
        while todo:
            nxt=links.pop(todo.pop())-seen
            seen.update(nxt)
            todo.extend(nxt)
        groups.append(sorted(seen))
    groups.sort(key=len,reverse=True)
    report.update(normal_suspects=suspects,components=len(groups),
                  largest=len(groups[0]),smaller=groups[1:])
    if seal_dir is not None:
        from seal_check import check
        report['seal']=check(path,seal_dir,report['sha256'],[item[0] for item in bounds],seal_width,manifest)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('save')
    p.add_argument('--budget',type=int,required=True)
    p.add_argument('--strict',action='store_true')
    p.add_argument('--check-covers',action='store_true',help='Require matching Car.save manifest and two shared-rib liners per wheel')
    p.add_argument('--check-seal',type=Path,metavar='DIR',help='Write multi-view open-bottom leak checks here')
    p.add_argument('--seal-width',type=int,default=1920,help='Long edge of each diagnostic view, in pixels')
    p.add_argument('--manifest',type=Path,help='Matching .parts.json when the BSG is installed separately')
    args=p.parse_args()
    if args.manifest and not (args.check_covers or args.check_seal):
        p.error('Use --manifest with --check-covers or --check-seal')
    result=audit(args.save,args.budget,args.check_covers,seal_dir=args.check_seal,
                 seal_width=args.seal_width,manifest=args.manifest)
    print(json.dumps(result,indent=2))
    if args.strict and (result['normal_suspects'] or result['components']!=1 or
                        (args.check_covers and not result['covers']['ok']) or
                        ('seal' in result and not result['seal']['ok'])):
        raise SystemExit(1)
