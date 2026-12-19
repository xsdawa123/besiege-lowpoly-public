"""Measure the actual Unity corner chains along both repaired rims."""
import sys
from pathlib import Path
import numpy as np
from hybridfit.codec import Spec,load,dump,checked
from seams import boundary
from parts import digest

def verify(folder,unity):
    report=load(folder/'report.json')
    meta=load(folder/'candidate/skins.json');keys=list(meta['records'])
    factor=meta['game_units_per_source']
    case=load(unity/'report.json')
    if list(case['sources'].values())!=[digest(folder/'candidate/skins.blocks.xml')]:raise ValueError('stale Unity output')
    points={}
    for line in (unity/'results.txt').read_text().splitlines():
        if line.startswith('case '):
            k=keys[int(line.split('_')[-1])]
            points[k]=[]
        elif line.startswith('v '):points[k].append(list(map(float,line.split()[1:])))
    def base(k):
        s=checked(Spec(**meta['records'][k]['spec']))
        v=np.asarray(points[k],np.float32).reshape(s.height+1,s.width+1,6)
        caps=[s.machine(v[:,:,:3]+sign*s.h*v[:,:,3:])/factor for sign in (1,-1)]
        return min(caps,key=lambda a:a[:,:,1].mean())
    floor=base(report['rim']['floor'])
    results=[]
    for k in report['rim']['rims']:
        wing=base(k)
        options=[]
        for i in range(4):
            for j in range(4):
                a,b=boundary(floor,i),boundary(wing,j)
                if a.shape!=b.shape:continue
                for other in (b,b[::-1]):
                    options.append((float(np.max(np.linalg.norm(a-other,axis=1))),i,j,len(a)))
        d,i,j,n=min(options)
        results.append(dict(rim=k,floor_edge=i,wing_edge=j,points=n,max_distance_source=d))
    dump(folder/'unity-rim.json',results)
    print(results)
    if len({r['floor_edge'] for r in results})!=2 or any(r['max_distance_source']>.0001 for r in results):raise ValueError('rim mismatch')
if __name__=='__main__':verify(*map(Path,sys.argv[1:]))
