from seam_probe import *
from collections import Counter
from views import view,inspect_seams
from deliver10 import orientations
saved=dest/'CurvedShell_16_Fix.bsg'


def shell_parameters(half):
    # Keep the slider in BuildSurface's mapper range. Tiny transforms blow
    # up the local-space coordinates even with a normal-sized world mesh.
    if not np.isfinite(half) or half < .0001:
        raise ValueError("Half-thickness is too small for scale >= 0.01")
    scale=max(.01, half/.08)
    return (scale,)*3, min(.08, half/scale)


def write(tag,filename=saved):
    d=np.load(dest/(tag+'.npz'))
    q,f,e,i=[d[name] for name in ['q','faces','edges','ids']]
    half=float(d['half'])
    nv=len(q)-len(e)
    scale,thickness=shell_parameters(half)
    specs=[Spec(q[r],q[nv+u],pos=tuple(q[r[0]]),scale=scale,thickness=thickness) for r,u in zip(f,i)]
    demo_save(specs,filename)
    xml=ET.parse(filename)
    blocks=xml.find('Blocks')
    ns=[b for b in blocks if b.get('id')=='71']
    es=[b for b in blocks if b.get('id')=='72']
    ss=[b for b in blocks if b.get('id')=='73']
    nodes={int(ix):node for ix,node in zip(f.flat,ns)}
    edges={int(ix):edge for ix,edge in zip(i.flat,es)}
    for h,edge in edges.items():
        for j,k in enumerate(['start','end']):
            edge.find("Data/*[@key='"+k+"']").text=nodes[e[h,j]].get('guid')
    for face,ix in zip(ss,i):
        face.find("Data/*[@key='edges']").text='|'.join(edges[h].get('guid') for h in ix)
    blocks[:]=[blocks[0]]+[nodes[k] for k in range(nv)]+[edges[k] for k in range(len(e))]+ss
    ET.indent(xml)
    xml.write(filename,encoding='utf-8',xml_declaration=True)
    got=[s for _,s in read_bsg(filename)]
    assert len(got)==len(f) and all(np.allclose(t.nodes,s.nodes) and np.allclose(t.mids,s.mids)
                                  for s,t in zip(specs,got))
    assert len(set(b.get('guid') for b in blocks))==len(blocks)
    assert set(Counter(i.flat).values())=={2}
    assert len(xml.find('Data/StringArray'))==0
    assert all(all(not edge.straight for edge in Surface(s).edges) for s in got)
    return got


def load_result(paths):
    cases=iter(unpack())
    for idx,filename in enumerate(paths):
        tiles=[]
        vertex_normals=[]
        joins=defaultdict(list)
        old=[s for _,s in read_bsg(filename)]
        for h,sp in enumerate(old):
            tag,p,n,tri=next(cases)
            assert tag==f's{idx}_{h}'
            s=Surface(sp)
            # Uniform positive scale and identity rotation for both samples.
            assert sp.rot==(0.,0.,0.,1.) and min(sp.scale)==max(sp.scale)>0
            p=p@np.array(s.linear,float).T+s.origin
            tri=tri[(tri[:,0]!=tri[:,1])&(tri[:,1]!=tri[:,2])&(tri[:,0]!=tri[:,2])]
            tiles.append(tr.Trimesh(p,tri,process=False))
            vertex_normals.append(n)
            # Pick the exact vertices of the outside (the edge wall has separate indices).
            grid,norm=s.grid()
            expected=s.machine(grid-s.h*norm)
            cos=(n@(-norm.reshape(-1,3)).T)
            dist=np.linalg.norm(p[:,None]-expected.reshape(-1,3),axis=-1)
            sel=(dist+100*(cos<.45)).argmin(0).reshape(grid.shape[:2])
            assert np.linalg.norm(p[sel]-expected,axis=-1).max()<.00005
            assert len(np.unique(sel))==sel.size
            for k,side in enumerate([sel[0],sel[:,-1],sel[-1,::-1],sel[::-1,0]]):
                a,b=sp.nodes[k],sp.nodes[(k+1)%4]
                if a>b:side=side[::-1]
                joins[tuple(sorted((a,b)))].append((p[side],n[side]))
        diffs=[]
        radiance=[]
        gaps=[]
        t=np.arange(32)*2.39996323
        y=np.linspace(-.97,.97,len(t))
        directions=np.stack([np.sqrt(1-y*y)*np.cos(t),y,np.sqrt(1-y*y)*np.sin(t)],1)
        for ((va,na),(vb,nb)) in joins.values():
            assert va.shape==vb.shape
            gaps.extend(np.linalg.norm(va-vb,axis=1))
            diffs.extend(np.degrees(np.arccos(np.clip((normalized(na)*normalized(nb)).sum(1),-1,1))))
            radiance.extend(np.abs(np.maximum(0,normalized(na)@directions.T)-np.maximum(0,normalized(nb)@directions.T)).ravel())
        def pct(a):
            return dict(median=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(np.max(a)))
        stats=dict(panels=len(old),seams=len(joins),pairs=len(diffs),full_thickness=2*old[0].thickness*old[0].scale[0],
                   normal_degrees=pct(diffs),exterior_pair_distance=pct(gaps),lambert_jump=pct(radiance),
                   mid_surface=inspect_seams(old))
        yield tr.util.concatenate(tiles),np.concatenate(vertex_normals),stats


def validate():
    m=demo()
    objs=[(m,RayMeshIntersector(m))]
    score=audit(m,count=160003)
    report={}
    files=[original,saved]
    for file,(mesh,_,stats) in zip(files,load_result(files)):
        stats['radial']=score(mesh)
        stats['extents']=mesh.extents.tolist()
        stats['sizes']=[[Surface(s).width,Surface(s).height] for _,s in read_bsg(file)]
        print(file.name,stats)
        report[file.stem]=stats
        objs.append((mesh,RayMeshIntersector(mesh)))
    views=[view(objs,o,shape=(288,288))[0] for o in orientations]
    for j,file in enumerate(files):
        record=report[file.stem]
        record['views']=[v[j] for v in views]
        record['min_iou']=min(v[j]['iou'] for v in views)
        print(file.stem,record['min_iou'])
    (dest/'result.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    write(sys.argv[1])
    probe([original,saved])
    validate()
