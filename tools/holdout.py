# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Evaluator only. Compare sealed readbacks on independent pre-drawn views, never train on them."""
import argparse
from pathlib import Path
import secrets
import numpy as np
import trimesh as tr
from parts import digest,read,write
from evaluate import score,compare

def require(condition,msg):
    if not condition:raise ValueError(msg)

def sources():
    return {k:digest(Path(__file__).with_name(k)) for k in ('evaluate.py','probe.py','autoview.py')}

def create(mesh,regions,dest):
    data=read(regions)
    require(data and 'all' not in data,'Register separate source windows')
    for k,v in data.items():
        a=np.array(v,float)
        require(a.shape==(2,3) and np.isfinite(a).all() and np.all(a[1]>a[0]),'Invalid box '+k)
    args=dict(mesh=digest(mesh),regions=data,seeds=['auto'+secrets.token_hex(8) for _ in range(3)],tools=sources())
    dest.mkdir(parents=True,exist_ok=False)
    write(dest/'protocol.json',args)
    (dest/'protocol.sha256').write_text(digest(dest/'protocol.json'))
    print('Store this fingerprint separately before generation',digest(dest/'protocol.json'))

def validate_protocol(src,protocol,sha):
    require(digest(protocol)==sha,'Changed protocol')
    p=read(protocol)
    require(digest(src)==p['mesh'],'Changed mesh')
    require(p['tools']==sources(),'Changed measurement code')
    require(p['regions'] and len(p['seeds'])==len(set(p['seeds']))==3,'Missing holdout')
    return p

def run(src,ref,candidate,protocol,sha,out):
    p=validate_protocol(src,protocol,sha)
    start=[digest(m) for m in [ref,candidate]]
    out.mkdir(parents=True,exist_ok=False)
    raw=np.load(src)
    source=tr.Trimesh(raw['v'],raw['f'],process=False)
    models=[tr.load(m,force='mesh',process=False) for m in (ref,candidate)]
    report=dict(reference=start[0],candidate=start[1],protocol=sha,results=[])
    for seed in p['seeds']:
        dirs=[out/tag/seed for tag in ['reference','candidate']]
        scores=[score(d,source,m,seed,p['regions']) for d,m in zip(dirs,models)]
        require(digest(dirs[0]/(seed+'_directions.json'))==digest(dirs[1]/(seed+'_directions.json')),'Different cameras')
        for s in scores:
            require(np.isfinite(np.array(list(s['metrics'].values()))).all() and np.isfinite(s['views']).all(),'Invalid sample')
        report['results'].append(dict(seed=seed,issues=compare(*scores),reference=scores[0],candidate=scores[1]))
    validate_protocol(src,protocol,sha)
    require(start==[digest(m) for m in [ref,candidate]],'Geometry changed during evaluation')
    report['geometry_only_pass']=not any(x['issues'] for x in report['results'])
    write(out/'report.json',report)
    print('Independent geometry only',[(x['seed'],x['issues']) for x in report['results']])
    return report['geometry_only_pass']

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='task',required=True)
    a=sub.add_parser('lock')
    for key in ['mesh','regions','dest']:a.add_argument(key,type=Path)
    b=sub.add_parser('score')
    for key in ['mesh','reference','candidate','protocol','out']:b.add_argument(key,type=Path)
    b.add_argument('--sha',required=True)
    args=parser.parse_args()
    if args.task=='lock':create(args.mesh,args.regions,args.dest)
    elif not run(args.mesh,args.reference,args.candidate,args.protocol,args.sha,args.out):raise SystemExit(2)
