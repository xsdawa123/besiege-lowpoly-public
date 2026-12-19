# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Show regressions even when the global mean has improved. Only same-run source residuals."""
import argparse
from pathlib import Path
import numpy as np
from hybridfit.codec import load,dump

def review(before,after):
    for key in ['seed','step','source_sha256','assignment_sha256']:
        if key not in before or before[key]!=after.get(key):raise ValueError('incomparable measurements: '+key)
    maps=[{r['name']:r for r in v['parts']} for v in (before,after)]
    if maps[0].keys()!=maps[1].keys():raise ValueError('part names changed')
    out=[]
    step=before['step']
    for k,a in maps[0].items():
        b=maps[1][k]
        if not min(a['hits'],b['hits']):
            out.append(dict(name=k,risks=['isolate'],priority=0.,hits=b['hits']))
            continue
        delta=np.array([b[m]-a[m] for m in ('mean','p95')])
        shift=np.array(b['median_source_minus_skin'])
        flags=[]
        if delta[0]>.15*step:flags.append('mean')
        if delta[1]>.5*step:flags.append('tail')
        if np.linalg.norm(shift)>.3*step:flags.append('bias')
        if b['mean']>step or b['p95']>2*step:flags.append('resample')
        importance=np.sqrt(b['hits'])*max(0,delta[0],delta[1]/3,np.linalg.norm(shift),b['mean']*.3)
        out.append(dict(name=k,risks=flags,priority=float(importance),hits=b['hits'],mean=b['mean'],
                        p95=b['p95'],increase=delta.tolist(),shift=shift.tolist()))
    return sorted(out,key=lambda r:-r['priority'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('before',type=Path)
    p.add_argument('after',type=Path)
    p.add_argument('out',type=Path)
    a=p.parse_args()
    if a.out.exists():p.error('use a fresh output')
    result=review(load(a.before/'residual.json'),load(a.after/'residual.json'))
    dump(a.out,result)
    for r in result:
        if r['risks']:
            print(r['name'],','.join(r['risks']),np.round(r.get('increase',[]),5),'source minus candidate',np.round(r.get('shift',[]),5))
