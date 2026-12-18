# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from pathlib import Path
import sys, numpy as np, uuid, hashlib
import os
sys.path.insert(0, os.environ.get('LPBENCH_TOOLS', str(Path(__file__).resolve().parents[3]/'tools')))
from hybridfit.codec import load, checked,Spec,write_records,ET,vec,fmt,dump,read_bsg
from scipy.spatial.transform import Rotation
from collections import Counter
folder=Path('../fit17/model')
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
if __name__=='__main__':
 write(Path('init.bsg'),folder/'skins.blocks.xml',[0,2.1,-3.3],[3.8,.66,10.526],([0,2.2,-2.7],[0,2.2,6.22],55))
