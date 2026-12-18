# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""One record per ID73. The sampled mesh is a view, never re-segmented."""
from pathlib import Path
from dataclasses import asdict
import json, copy, uuid
import numpy as np
import trimesh as tr
import xml.etree.ElementTree as ET
from hashlib import sha256
from .surface import Spec, Surface, read_bsg
from .primitive import transform,unit,readmesh,field,vec,fmt

def dump(path,obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False,default=lambda x:x.tolist()),encoding='utf8')

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def prism(p,delta,scale=1):
    p=np.asarray(p)*scale
    d=np.asarray(delta)*scale/2
    return controls(p+d,d)

def controls(q,d,m=None):
    q=np.asarray(q)
    n=unit(np.cross(q[1]-q[0],q[2]-q[0]))
    s,r=transform(n,d,10)
    if m is not None:
        from scipy.spatial.transform import Rotation
        # In-plane scaling leaves the extrusion invariant. Align the thin circle
        # in XY to avoid cancellation in the game's local finite differences.
        chord=(q+np.roll(q,-1,axis=0))*.5
        sag=m-chord
        mag=np.linalg.norm(sag,axis=1)
        if min(mag)<.00925:raise ValueError('cylinder below reliable curved-edge threshold, increase game scale')
        if min(mag)<.01015:m=chord+sag*np.maximum(.01015/mag,1.)[:,None]
        x,y=map(unit,(q-q.mean(0))[:2])
        r=Rotation.from_matrix(np.array([x,y,np.cross(x,y)]).T).as_quat()
        length=np.linalg.norm(d)/10
        s=[max(.0025,min(length,.006))]*2+[length]
    return Spec(q,(q+np.roll(q,-1,axis=0))/2 if m is None else m,pos=q[0],scale=s,rot=r,thickness=10.)

def existing(path,factor,skip=()):
    base={}
    for name,k,(q,d,c) in readmesh(path,skip):
        if k=='triangle':
            raise ValueError('Unsupported mesh. Supply the original ID73 control records, not a tessellated surface.')
        base[name]=controls(q*factor,d*factor,None if c is None else c*factor)
    return base

def sample(spec,factor=1):
    u=Surface(spec)
    a,f=u.mesh()
    if not np.isfinite(a).all() or not len(a):raise ValueError('nonfinite or empty')
    return tr.Trimesh(a.astype(float)/factor,f,process=False)

def checked(spec):
    if spec.mask or min(spec.scale)<=0 or not 0.005<=spec.thickness<=10:raise ValueError('invalid scale, reversed edge or thickness')
    u=Surface(spec)
    if min(spec.scale)<.0001 or abs(u.nodes).max()>30000:raise ValueError('unsafe local scale, inspect UVs')
    p,n=u.grid()
    if np.any(np.linalg.norm(n,axis=2)<.95):raise ValueError('singular grid')
    return u

def xml(records,path):
    # Only a 71/72/73 block list, no game installation or vehicle mechanics.
    from .schema import template as make_template
    template=make_template()
    blocks={b.get('id'):b for b in template.iter('Block')}
    group=ET.Element('Blocks')
    def block(t,p,s=(1,1,1),r=(0,0,0,1)):
        b=copy.deepcopy(blocks[str(t)])
        b.set('guid',str(uuid.uuid4()))
        for k,v in zip(('Position','Scale','Rotation'),(p,s,r)):vec(b.find('Transform/'+k),v)
        group.append(b)
        return b
    for name,item in records.items():
        sp=Spec(**item['spec'])
        checked(sp)
        v=[block(71,a).get('guid') for a in sp.nodes];loop=[]
        for j,m in enumerate(sp.mids):
            e=block(72,m);loop.append(e.get('guid'))
            field(e,'start').text=v[j];field(e,'end').text=v[(j+1)%len(v)]
        b=block(73,sp.pos,sp.scale,sp.rot)
        field(b,'edges').text='|'.join(loop)
        field(b,'bmt-thickness').text=fmt(sp.thickness)
        field(b,'bmt-version').text=str(sp.version)
    ET.indent(group)
    ET.ElementTree(group).write(path,encoding='utf-8')
    specs=list(read_bsg(path))
    if len(specs)!=len(records):raise ValueError('count changed')
    worst=0.
    for (name,item),(guid,sp) in zip(records.items(),specs):
        before,after=[checked(x) for x in (Spec(**item['spec']),sp)]
        if (before.width,before.height,[e.straight for e in before.edges])!=(after.width,after.height,[e.straight for e in after.edges]):raise ValueError('sampling changed '+name)
        worst=max(worst,float(abs(before.mesh()[0]-after.mesh()[0]).max()))
    if worst>.0001:raise ValueError(('roundtrip drift',worst))
    return worst

def entry(spec,kind,parents):
    u=checked(spec)
    data=dict(spec=asdict(spec),kind=kind,from_units=parents,grid=[u.width,u.height],curved_edges=sum(not x.straight for x in u.edges))
    if kind=='circle':
        if data['curved_edges']!=4:raise ValueError('circle misclassified as straight')
        center=np.mean(spec.nodes,axis=0)
        data['control_offset']=float(abs(np.linalg.norm(np.asarray(spec.mids)-center,axis=1)-np.linalg.norm(np.asarray(spec.nodes)-center,axis=1)).max())
    return data

def write_records(path,recs,factor):
    path=Path(path)
    meta=dict(version=1,game_units_per_source=factor,records=recs)
    if (path/'all.glb').exists():meta['glb_sha256']=sha256((path/'all.glb').read_bytes()).hexdigest()
    dump(path/'skins.json',meta)
    return xml(load(path/'skins.json')['records'],path/'skins.blocks.xml')
