"""从本机存档和合成用例生成输入，再与隔离 Unity 中的游戏方法对照。"""
from pathlib import Path
from collections import Counter, defaultdict
from hashlib import sha256
import subprocess
import json
import numpy as np
from surface import Surface, Spec, read_bsg, xyz

here = Path(__file__).resolve().parent
bench = here.parent/'work/surface_math/bench'
sample = Path('E:/SteamLibrary/steamapps/common/Besiege/Besiege_Data/SavedMachines/XM800T_V12_149.bsg')


def synthetic():
    quad = xyz([[0,0,0],[4,0,0],[4,3,0],[0,3,0]])
    tri = xyz([[0,0,0],[4,0,0],[1,3,0]])
    def case(p, offsets=None, **kw):
        mid = (p + np.roll(p,-1,axis=0))/2
        for i,offset in (offsets or {}).items():
            mid[i] += offset
        return Spec(p,mid,**kw)
    yield 'plane',case(quad)
    yield 'twist',case(xyz([[0,0,0],[4,0,0],[4,3,1],[0,3,0]]))
    yield 'skew',case(xyz([[0,0,0],[3,0,0],[5,3,2],[2,3,0]]))
    yield 'below',case(quad,{0:[0,0,.00999]})
    yield 'threshold',case(quad,{0:[0,0,.01]})
    yield 'above',case(quad,{0:[0,0,.01001]})
    yield 'collinear',case(quad,{0:[.8,0,0]})
    yield 'sharp',case(quad,{0:[0,0,3]},mask=1)
    yield 'arch',case(quad,{0:[0,0,1]})
    yield 'barrel',case(quad,{0:[0,0,1],2:[0,0,1]},mask=10)
    yield 'across',case(quad,{1:[0,0,1],3:[0,0,1]},mask=6)
    yield 'short',case(tri/5)
    yield 'long',case(tri*4)
    yield 'old',case(quad,version=1,thickness=10)
    yield 'thin',case(tri,thickness=0)
    yield 'scaled',case(quad,{0:[0,0,.5]},pos=(1,2,3),scale=(.2,.3,.15),
                         rot=(0,0,.6,.8),thickness=10,mask=11)
    for p in (tri,quad):
        offsets = [[.4,.2,.55],[-.3,.5,-1],[.1,.2,1.7],[-.5,.1,.2]]
        for mask in range(1<<len(p)):
            moves = {i:offsets[i] for i in range(len(p)) if (mask>>i)&1}
            yield f'mix{len(p)}_{mask}',case(p,moves,mask=mask^5)


def encode(name, sp):
    row = [name,len(sp.nodes),sp.mask,*sp.pos,*sp.rot,*sp.scale,sp.version,sp.thickness,
           *np.ravel(sp.nodes),*np.ravel(sp.mids)]
    return ' '.join(map(str,row))+'\n'


def compare(dataset):
    lines = iter((bench/'results.txt').read_text().splitlines())
    counts, maxima, worst = Counter(), defaultdict(float), {}
    def read(tag):
        parts = next(lines).split()
        assert parts[0]==tag,parts
        return parts[1:]
    def rows(tag,count):
        return xyz([read(tag) for _ in range(count)])
    def err(key,delta):
        d = float(np.linalg.norm(delta,axis=-1).max())
        assert np.isfinite(d), (key,name)
        if d>maxima[key]:
            maxima[key],worst[key] = d,name
    for name,sp in dataset:
        assert read('case')==[name]
        s = Surface(sp)
        counts['cases']+=1
        counts['tri' if len(sp.nodes)==3 else 'quad']+=1
        for i,e in enumerate(s.edges):
            idx,straight,length,angle=read('edge')
            assert int(idx)==i and int(straight)==e.straight,(name,i)
            counts['straight' if e.straight else 'curved']+=1
            counts['reversed']+=int(e.reverse)
            err('edge',e.raw(np.linspace(0,1,33,dtype=np.float32))-rows('e',33))
            counts['edge_points']+=33
        assert list(map(int,read('grid')))==[s.width,s.height],name
        counts[f'{s.width}x{s.height}']+=1
        uv = np.meshgrid(*[np.linspace(0,1,13,dtype=np.float32)]*2)
        p = s.point(*uv,local=True).reshape(-1,3)
        err('surface_machine',(p-rows('p',len(p)))@s.linear.T)
        counts['surface_points']+=len(p)
        p,n = s.grid()
        v = rows('v',p.size//3)
        err('grid_machine',(p.reshape(-1,3)-v[:,:3])@s.linear.T)
        err('normal_local',n.reshape(-1,3)-v[:,3:])
        counts['grid_points']+=len(v)
        nverts,nindices=map(int,read('mesh'))
        actual = rows('m',nverts)
        indices = np.array(read('indices'),dtype=int).reshape(-1,3)
        assert indices.size==nindices
        expected,tris = s.mesh(local=True)
        # Unity Mesh.Optimize 可重排并复制侧面点。按双向最近距离核验全部位置。
        delta=(expected[:,None,:]-actual[None,:,:])@s.linear.T
        dist=np.linalg.norm(delta,axis=-1)
        err('mesh_machine',np.r_[dist.min(0),dist.min(1)][:,None])
        # A second check includes all triangle corners and winding. Mesh.Optimize
        # can reorder indices. Use Unity's own grid for this topology-only test.
        ref = np.vstack([v[:,:3]+s.h*v[:,3:], v[:,:3]-s.h*v[:,3:]])
        def key(q):
            return tuple(0.0 if x==0 else float(x) for x in q)
        def oriented(tri):
            a,b,c=map(key,tri)
            return min((a,b,c),(b,c,a),(c,a,b))
        actual_tris=Counter(oriented(t) for t in actual[indices])
        expected_tris=Counter(oriented(t) for t in ref[tris])
        assert not expected_tris-actual_tris, name
        extra=actual_tris-expected_tris
        assert all(a==b==c for a,b,c in extra), name
        counts['padding_triangles']+=sum(extra.values())
        counts['matched_triangles']+=len(tris)
        counts['mesh_vertices']+=nverts
        counts['mesh_indices']+=nindices
    assert next(lines)=='done'
    assert maxima['edge']<1e-5 and maxima['surface_machine']<1e-4 and maxima['grid_machine']<1e-4
    assert maxima['normal_local']<2e-4 and maxima['mesh_machine']<3e-4
    return dict(counts=counts,max_distance=dict(maxima),worst=worst)


if __name__=='__main__':
    cases=list(synthetic())
    cases.extend(('xm'+str(i),s) for i,(_,s) in enumerate(read_bsg(sample)))
    bench.mkdir(parents=True,exist_ok=True)
    (bench/'inputs.txt').write_text(''.join(encode(k,v) for k,v in cases),encoding='ascii')
    subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(here/'probe.ps1')],check=True)
    report=compare(cases)
    report['sha256']={p.name:sha256(p.read_bytes()).hexdigest() for p in
                     [sample,bench/'Bench_Data/Managed/Assembly-CSharp.dll',bench/'inputs.txt',bench/'results.txt']}
    print(json.dumps(report,indent=2))
    (here/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
