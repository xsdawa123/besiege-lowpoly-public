# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from pathlib import Path
import sys, numpy as np, uuid, hashlib
import os
sys.path.insert(0, os.environ.get('LPBENCH_TOOLS', str(Path(__file__).resolve().parents[2]/'tools')))
from hybridfit.codec import load, checked,Spec,write_records,ET,vec,fmt,dump,read_bsg

folder=Path(sys.argv[1])
meta=load(folder/'skins.json')
names=list(meta['records'])
labels=load(folder/'units.json')
assert len(names)==150 and meta['glb_sha256']==hashlib.sha256(folder.joinpath('all.glb').read_bytes()).hexdigest()
def write(path,xml,ball,scale,line):
 from hybridfit.schema import template
 tree=template();root=tree.getroot();root.set('name',path.stem)
 vec(root.find('Global/Position'),[0,1.5,0])
 B=root.find('Blocks');B[:]=[]
 def add(i,p,scale):
  b=ET.SubElement(B,'Block',id=str(i),guid=str(uuid.uuid4()));t=ET.SubElement(b,'Transform')
  for key,value in zip(['Position','Rotation','Scale'],[p,[0,0,0,1],scale]):vec(ET.SubElement(t,key),value)
  data=ET.SubElement(b,'Data');ET.SubElement(data,'String',key='bmt-TransformHolder')
  return data
 core=add(0,np.array(ball)-[0,0,.5],[1]*3)
 ET.SubElement(core,'Integer',key='bmt-version').text='1'
 hull=add(35,ball,scale)
 ET.SubElement(hull,'Single',key='bmt-mass').text='5'
 B.extend(ET.parse(xml).getroot())
 A,Z,S=line
 data=add(7,A,[.00001,.00001,S])
 ET.SubElement(data,'Single',key='bmt-length').text='0'
 for key in ('bmt-start-rotation','bmt-end-rotation','start-position','end-position','start-rotation','end-rotation'):
  v=ET.SubElement(data,'Vector3',key=key)
  for k,f in zip('XYZ',(np.array(Z)-A)/S if key=='end-position' else [0,0,0]):ET.SubElement(v,k).text=fmt(f)
 ET.indent(tree,space='    ')
 path.write_bytes(b'<?xml version="1.0" encoding="utf-8"?>\n<!--Besiege machine save file. Generated with Besiege LowPoly by xsd. https://github.com/xsdawa123/besiege-lowpoly-public -->\n'+ET.tostring(root,encoding='utf-8'))

# Static exterior only. Both ends of the last brace intentionally cover multiple targets.
ball=[0,3.6,-2.25];scale=[4,.87,10]
from hybridfit.codec import entry, sample
import copy,trimesh as tr
out=Path('deliver')/'T29_150_V18'
out.mkdir(exist_ok=False,parents=True)
assert not out.with_suffix('.bsg').exists()
records=copy.deepcopy(meta['records'])
for i,k in enumerate(names):
 rec=records[k];sp=Spec(**rec['spec']);shift=np.zeros(3)
 if labels[i]['zone'] in ['trackL','trackR']:
  sign=1 if i<30 else -1
  j=i%30
  # Stagger the inner face only. The outer tread plane and every YZ corner stay fixed.
  offset=([-.0625,0,.0625]+[-.03125,.03125]*5)[(j+4)%13]
  shift[0]=sign*offset
  sp.scale=[s-offset/10 for s in sp.scale]
 # Align the rear cap's local origin to avoid normal round-off in Unity 5.4.
 elif i==113:
  sp.pos=[0,11.3,-5.778]
 elif i in (100,106):
  shift[1]=.0125
  sp.scale[1]-=.00125
 elif i in (104,112):
  delta=1 if i==104 else -1
  shift=np.array([0,-.012,.0036])*delta
  sp.scale[1]+=np.linalg.norm(shift)*delta/10
 elif i in (130,131,132,133):
  shift[2]=.0105 if i%2==0 else -.0105
  sp.scale[2]-=shift[2]/10
 else:continue
 sp.nodes=np.array(sp.nodes)+shift;sp.mids=np.array(sp.mids)+shift;sp.pos=np.array(sp.pos)+shift
 records[k]=entry(sp,rec['kind'],rec['from_units'])
 assert (rec['grid'],rec['curved_edges'])==(records[k]['grid'],records[k]['curved_edges'])
print('roundtrip',write_records(out,records,4))
write(out.with_suffix('.bsg'),out/'skins.blocks.xml',ball,scale,([0,3.8,-1.9],[0,3.8,8.32],126))
s=tr.Scene()
for k,(_,sp),(_,orig) in zip(names,read_bsg(out.with_suffix('.bsg')),read_bsg(folder/'skins.blocks.xml'),strict=True):
 a=sample(sp,4);b=sample(orig,4)
 if a.volume<0:a.invert()
 s.add_geometry(a,node_name=k,geom_name=k)
 d=(a.vertices-b.vertices)*1000
 if labels[names.index(k)]['zone'] in ('trackL','trackR'):
  assert np.max(abs(d[:,1:]))<.002
  assert np.max(abs(d[abs(b.vertices[:,0])>1.8]))<.002
 elif abs(d).max()>.001:
  print(k,np.round(np.max(abs(d),axis=0),4),[round(float(np.max(abs(z))),5) for z in np.split(d,2)])
s.export(str(out/'back.glb'))
u=tr.boolean.union(list(s.geometry.values()),engine='manifold')
print('shells',len(u.split(only_watertight=False)),u.is_watertight,u.volume)
for m in u.split(only_watertight=False)[:6]:print(m.bounds.flatten(),m.volume)

assert u.is_volume and len(u.split(only_watertight=False))==1
