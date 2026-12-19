# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Validate interface probes on source geometry before fitting anything."""
import argparse,copy,hashlib
from pathlib import Path
import numpy as np
from interfaces import project,compare
from parts import read,write,partition,digest

def check(tri,ids,windows):
    if not windows or len({w['name'] for w in windows})!=len(windows):
        raise ValueError('empty plan or duplicate window names')
    records=[]
    available=set(ids)
    for window in windows:
        for scale in (1,2):
            c=copy.deepcopy(window)
            row=dict(name=c['name'],scale=scale,errors=[])
            records.append(row)
            try:
                if not c['parts'] or not set(c['parts'])<=available:
                    raise ValueError('missing source part')
                view=np.cross(c['row'],c['col'])
                row['eye_direction']=view.tolist()
                if 'expected_eye' in c:
                    expected=np.asarray(c['expected_eye'],float)
                    if expected.shape!=(3,) or not np.isfinite(expected).all() or not np.linalg.norm(expected):
                        raise ValueError('invalid expected_eye')
                    if not np.allclose(expected/np.linalg.norm(expected),view,atol=1e-6):
                        row['errors'].append('unexpected viewing side')
                c['size']=[i*scale for i in c['size']]
                c['step']/=scale
                if 'channel' in c:
                    c['channel']['columns']=[[l*scale,r*scale] for l,r in c['channel']['columns']]
                a=project(tri[np.isin(ids,c['parts'])],c)
                valid=np.isfinite(a)
                row['hits']=int(valid.sum())
                row['fraction']=float(valid.mean())
                q,_=compare(a,a,c)
                if 'channel_src' in q:row['channel_depth']=q['channel_src']
                row['errors'].extend(q['flags'])
            except ValueError as e:
                row['errors'].append(str(e))
    return records

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--windows',type=Path)
    a=parser.parse_args()
    if a.output.exists():parser.error('use a fresh file')
    p=a.project
    source=p/'input/mesh.npz'
    config=a.windows or p/'interfaces.json'
    rows,ids=partition(p/'inventory',p/'plan.json')
    mesh=np.load(source)
    data=check(mesh['v'][mesh['f']],ids,read(config))
    bad=[r for r in data if r['errors']]
    write(a.output,dict(source=digest(source),config=digest(config),assignment_sha256=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest(),parts=[x['name'] for x in rows],measurements=data))
    print(len(data),'source samples across both resolutions, failures',len(bad))
    if bad:
        print(*bad,sep='\n')
        raise SystemExit(2)

if __name__=='__main__':main()
