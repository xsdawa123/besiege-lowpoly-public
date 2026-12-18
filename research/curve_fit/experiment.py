"""Exploratory fitting of ID73 panels on parameterized mesh regions."""
from pathlib import Path
import argparse, sys, json, itertools, copy, uuid
import xml.etree.ElementTree as ET
import numpy as np
import trimesh as tr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/'surface_math'),str(HERE.parent/'work/surface_math/raylib')]
from surface import Spec,Surface,read_bsg
from trimesh.ray.ray_pyembree import RayMeshIntersector

H = .025  # physical half thickness in blocks
SOURCE = Path('D:/SaharaLP/input/mesh.npz')
TEMPLATE = Path('D:/Poly2A8NO/template.xml')


def normalized(a):
    return a / np.linalg.norm(a,axis=-1,keepdims=True)


def cast(intersector,origins,dirs):
    positions,idx,faces = intersector.intersects_location(origins,dirs,multiple_hits=False)
    out = np.full_like(origins,np.nan,dtype=float)
    out[idx] = positions
    return out,idx,faces


def project(mesh,origins,dirs):
    p,idx,faces = cast(RayMeshIntersector(mesh),origins,dirs)
    if len(idx)!=len(origins):
        raise ValueError(f'{len(origins)-len(idx)} missing control point rays. Split the input at holes.')
    n = np.empty_like(p)
    n[idx] = mesh.face_normals[faces]
    n[(n*dirs).sum(1)>0] *= -1
    return p-H*n


def cubed_sphere(n):
    # Shared edge samples, with equal angular steps on the underlying cube.
    t = np.tan(np.linspace(-np.pi/4,np.pi/4,n+1))
    quads=[]
    for k,sign in itertools.product(range(3),(-1,1)):
        for i,j in itertools.product(range(n),repeat=2):
            q=np.zeros((4,3))
            q[:,k]=sign
            q[:,(k+1)%3]=t[[i,i+1,i+1,i]]
            q[:,(k+2)%3]=t[[j,j,j+1,j+1]]
            quads.append(q if sign==1 else q[::-1])
    return np.array(quads)


def rectangular(n):
    # This chart covers a solid part of one side of the Sahara turret.
    x=np.linspace(.39,.75,n+1)
    z=np.linspace(.36,.88,n+1)
    return np.array([np.c_[x[[i,i+1,i+1,i]],np.zeros(4),z[[j,j,j+1,j+1]]]
                     for i,j in itertools.product(range(n),repeat=2)])


def demo():
    # Analytic formula only constructs the input. Fitting only sees triangles.
    m=tr.creation.icosphere(subdivisions=7)
    x,y,z=m.vertices.copy().T
    radius=1+.13*z+.10*(x*x-y*y)*z+.06*np.sin(3*y+z)*x
    m.vertices=m.vertices*radius[:,None]*[3.3,2.1,5.0]
    return m


def sahara():
    a=np.load(SOURCE)
    m=tr.Trimesh(a['v'],a['f'][slice(*a['offsets'][3:5])])
    m=max(m.split(only_watertight=False,repair=False),key=lambda part:part.area)
    # In this test the chart is 1.8 by 2.6 blocks.
    m.apply_scale(5.)
    return m


def rays(mesh,uv,plane):
    if plane:
        origins=uv*5.
        origins[:,1]=12.
        return origins,np.broadcast_to([0.,-1.,0.],origins.shape).copy()
    center=mesh.bounds.mean(0)
    d=normalized(uv*mesh.extents)
    return center+d*np.linalg.norm(mesh.extents),-d


def controls(mesh,n,plane):
    quads=rectangular(n) if plane else cubed_sphere(n)
    coords=np.concatenate([quads,(quads+np.roll(quads,-1,axis=1))/2],axis=1)
    values,inverse=np.unique(coords.reshape(-1,3).round(12),axis=0,return_inverse=True)
    q=project(mesh,*rays(mesh,values,plane))[inverse].reshape(-1,8,3)
    return q[:,:4],q[:,4:]


def panels(ctrl,amount):
    nodes,arc=ctrl
    chord=(nodes+np.roll(nodes,-1,axis=1))/2
    mids=chord+amount*(arc-chord)
    return [Spec(q,m,pos=tuple(q[0]),scale=(H/10,)*3,thickness=10) for q,m in zip(nodes,mids)]


def assemble(specs):
    tiles=[]
    for sp in specs:
        p,f=Surface(sp).mesh()
        tiles.append(tr.Trimesh(p,f,process=False))
    return tr.util.concatenate(tiles)


def audit(mesh,plane=False,count=32000):
    if plane:
        x,z=np.random.default_rng(7381).uniform([.39,.36],[.75,.88],(count,2)).T
        origins,dirs=rays(mesh,np.c_[x,np.zeros(len(x)),z],True)
    else:
        # Equal-area directions unrelated to the cube chart.
        i=np.arange(count)+.5
        a=2.399963229728653*i
        z=1-2*i/count
        r=np.sqrt(1-z*z)
        dirs=-np.c_[r*np.cos(a),r*np.sin(a),z]
        origins=mesh.bounds.mean(0)-dirs*np.linalg.norm(mesh.extents)
    truth,idx,_=cast(RayMeshIntersector(mesh),origins,dirs)
    if len(idx)!=count:
        raise ValueError(f'{count-len(idx)} reference misses, review selected domain')
    def score(output):
        got,k,_=cast(RayMeshIntersector(output),origins,dirs)
        if len(k)==0:
            raise ValueError('No output intersections')
        delta=np.linalg.norm(got[k]-truth[k],axis=1)
        return dict(rays=count,miss=count-len(k),mean=float(delta.mean()),
                    p95=float(np.quantile(delta,.95)),maximum=float(delta.max()))
    return score


def trial(mesh,levels,plane=False):
    score=audit(mesh,plane)
    values=[]
    for n in levels:
        ctrl=controls(mesh,n,plane)
        for mode in ['straight','curved']:
            specs=panels(ctrl,mode=='curved')
            out=assemble(specs)
            row=dict(n=n,count=len(specs),mode=mode,**score(out))
            print(row,flush=True)
            values.append(row)
    return values


def demo_save(specs,name):
    # Keep nodes independent across panels, as in the existing converter.
    root=ET.parse(TEMPLATE).getroot()
    blocks=root.find('Blocks')
    by_id={b.get('id'):b for b in blocks}
    blocks.clear()
    root.set('name',name.stem)
    def vec(el,vals):
        el.attrib.update({k:format(float(v),'.12g') for k,v in zip('xyzw',vals)})
    vec(root.find('Global/Position'),[0,6,0])
    def block(key,p,scale=(1,1,1)):
        b=copy.deepcopy(by_id[str(key)])
        b.set('guid',str(uuid.uuid5(uuid.NAMESPACE_URL,name.stem+':'+str(len(blocks)))))
        for tag,value in zip(('Position','Scale','Rotation'),(p,scale,[0,0,0,1])):
            vec(b.find('Transform/'+tag),value)
        blocks.append(b)
        return b
    def field(b,k,v):
        b.find("Data/*[@key='"+k+"']").text=str(v)
    block(0,[0,0,0])
    for sp in specs:
        ids=[block(71,p).get('guid') for p in sp.nodes]
        edges=[]
        for i,p in enumerate(sp.mids):
            e=block(72,p)
            field(e,'start',ids[i])
            field(e,'end',ids[(i+1)%4])
            edges.append(e.get('guid'))
        b=block(73,sp.pos,sp.scale)
        field(b,'edges','|'.join(edges))
        field(b,'bmt-thickness',sp.thickness)
        field(b,'bmt-version',sp.version)
    ET.indent(root)
    ET.ElementTree(root).write(name,encoding='utf-8',xml_declaration=True)
    result=[s for _,s in read_bsg(name)]
    assert len(result)==len(specs)
    assert len(blocks)==1+9*len(specs)
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mesh',type=Path,help='optional star-shaped mesh in game units, centered on its bounding box')
    ap.add_argument('--out',type=Path,default=HERE/'results')
    ap.add_argument('--sahara',action='store_true',help='also run local turret chart test')
    ap.add_argument('--save-demo',action='store_true',help='use local template to write a synthetic geometry-only test')
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    model=tr.load(args.mesh,force='mesh') if args.mesh else demo()
    stats=dict(faces=len(model.faces),bounds=model.bounds.tolist(),radial=trial(model,range(1,6)))
    if args.sahara:
        stats['turret']=trial(sahara(),range(1,5),True)
    if args.save_demo and not args.mesh:
        specs=panels(controls(model,3,False),1.)
        got=demo_save(specs,args.out/'CurvedShell_54.bsg')
        out=assemble(got)
        stats['readback']=audit(model)(out)
        out.export(args.out/'CurvedShell_54.obj')
    (args.out/'stats.json').write_text(json.dumps(stats,indent=2))
