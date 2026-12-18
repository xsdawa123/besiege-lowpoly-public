from experiment import *
from views import inspect_seams,view
from collections import Counter
import hashlib,subprocess
import verify

folder=HERE/'ten'
bsg=folder/'CurvedShell_10.bsg'
orientations=[[1,0,0],[0,1,0],[0,0,1],[-1,0,0],[0,-1,0],[0,0,-1],
              [1,.54,.61],[-.8,.79,.5],[1,-.58,.96],[-.51,-.96,-1]]


def emit(tag):
    a=np.load(folder/(tag+'.npz'))
    q,f,e,i=[a[k] for k in ['q','faces','edges','ids']]
    assert f.shape==(10,4) and e.shape==(20,2)
    sp=panels((q[f],q[i+12]),1)
    # Use the existing XML template and intern the geometric vertices and edges.
    demo_save(sp,bsg)
    xml=ET.parse(bsg)
    blocks=xml.find('Blocks')
    ns=[b for b in blocks if b.get('id')=='71']
    es=[b for b in blocks if b.get('id')=='72']
    ss=[b for b in blocks if b.get('id')=='73']
    nodes={int(ix):node for ix,node in zip(f.flat,ns)}
    edges={int(ix):edge for ix,edge in zip(i.flat,es)}
    def field(b,k,v):
        b.find("Data/*[@key='"+k+"']").text=str(v)
    for h,edge in edges.items():
        for m,k in enumerate(['start','end']):
            field(edge,k,nodes[e[h,m]].get('guid'))
    for face,ix in zip(ss,i):
        field(face,'edges','|'.join(edges[h].get('guid') for h in ix))
    blocks[:]=[blocks[0]]+[nodes[k] for k in range(12)]+[edges[k] for k in range(20)]+ss
    ET.indent(xml)
    xml.write(bsg,encoding='utf-8',xml_declaration=True)
    got=[s for _,s in read_bsg(bsg)]
    assert len(got)==10 and all(np.allclose(t.nodes,s.nodes) and np.allclose(t.mids,s.mids)
                                for s,t in zip(sp,got))
    assert len(set(b.get('guid') for b in blocks))==len(blocks)==43
    assert Counter(b.get('id') for b in blocks)=={'0':1,'71':12,'72':20,'73':10}
    assert set(Counter(i.flat).values())=={2}
    assert all(all(not edge.straight for edge in Surface(s).edges) for s in got)
    return got


def unity():
    cases=[('panel'+str(i+1),s) for i,(_,s) in enumerate(read_bsg(bsg))]
    assert len(cases)==10
    bench=HERE.parent/'work/surface_math/ten_bench'
    bench.mkdir(parents=True,exist_ok=True)
    verify.bench=bench
    (bench/'inputs.txt').write_text(''.join(verify.encode(k,v) for k,v in cases),encoding='ascii')
    source=HERE.parent/'surface_math'
    script=(source/'probe.ps1').read_text().replace(
        '$root=Split-Path $PSScriptRoot',"$root='"+str(HERE.parent)+"'").replace(
        'work\\surface_math\\bench','work\\surface_math\\ten_bench').replace(
        '$PSScriptRoot\\probe.cs',str(source/'probe.cs'))
    (bench/'run.ps1').write_text(script,encoding='utf-8-sig')
    subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(bench/'run.ps1')],check=True)
    r=verify.compare(cases)
    r['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 [bsg,bench/'Bench_Data/Managed/Assembly-CSharp.dll',bench/'inputs.txt',bench/'results.txt']}
    (folder/'unity.json').write_text(json.dumps(r,indent=2))
    print(r)


def details(src,sp):
    from scipy.spatial import cKDTree
    tree=cKDTree(src.vertices)
    angles=[]
    model=assemble(sp)
    checks=[]
    for s in sp:
        p,tri=Surface(s).mesh()
        tile=tr.Trimesh(p,tri,process=False)
        assert tile.is_watertight and tile.is_volume
        n=len(p)//2
        ext=tri[:4*Surface(s).width*Surface(s).height].reshape(-1,4,3)[:,2:].reshape(-1,3)
        a,b,c=p[ext].transpose(1,0,2)
        nt=src.vertex_normals[tree.query((a+b+c)/3)[1]]
        normals=normalized(np.cross(b-a,c-a))
        angles.extend(np.degrees(np.arccos(np.clip((nt*normals).sum(1),-1,1))))
        checks.append(float(np.min((normalized(np.cross(b-a,c-a))*normalized((a+b+c)/3-src.bounds.mean(0))).sum(1))))
    assert min(checks)>0
    assert max(angles)<20.
    return dict(panel_count=len(sp),outward_cosine_min=min(checks),bounds=model.bounds.tolist(),
                normal_degrees_p95_max=np.percentile(angles,[95,100]).tolist(),
                extents=model.extents.tolist(),sizes=[[Surface(s).width,Surface(s).height] for s in sp],
                seams=inspect_seams(sp))


def full(tag):
    m=demo()
    stats={'name':tag,'reference':dict(bounds=m.bounds.tolist(),faces=len(m.faces),extents=m.extents.tolist())}
    sp=emit(tag)
    old=[s for _,s in read_bsg(HERE/'results/CurvedShell_54.bsg')]
    meshes=[m,assemble(old),assemble(sp)]
    meshes[-1].export(folder/'CurvedShell_10.obj')
    objs=[(mesh,RayMeshIntersector(mesh)) for mesh in meshes]
    stats['ten']=details(m,sp)
    score=audit(m)
    stats['radial_32k']=[score(mesh) for mesh in meshes[1:]]
    score=audit(m,count=160003)
    stats['radial_160k']=[score(mesh) for mesh in meshes[1:]]
    stats['views']=[]
    for direction in orientations:
        result,_=view(objs,direction,shape=(288,288))
        stats['views'].append(dict(direction=direction,previous=result[0],current=result[1]))
    print(stats['ten'],stats['radial_32k'],stats['radial_160k'])
    for label in ['previous','current']:
        print(label, min(v[label]['iou'] for v in stats['views']),max(v[label]['depth95'] for v in stats['views']))
    (folder/'audit.json').write_text(json.dumps(stats,indent=2))
    unity()


if __name__=='__main__':
    full(sys.argv[1] if len(sys.argv)>1 else 'refinefair')
