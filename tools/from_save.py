"""Stage a save and its companion mapping for a geometry-only replay without touching gameplay blocks."""
from residual import straight_triangle
from relief import meshes,copy_inputs
from hybridfit.codec import checked,sample,Spec,dump,load
from hybridfit.surface import read_bsg
from hybridfit.tracks import verify
from parts import partition,digest
import numpy as np,trimesh as tr,shutil,sys
from pathlib import Path
from xml.etree import ElementTree as ET
from collections import Counter
def stage(source,record,save,out):
    data=load(record/'skins.json');f=data['game_units_per_source'];records=data['records']
    rows=load((record if (record/'plan.json').is_file() else source)/'plan.json')
    if [r['select'] for r in rows]!=[r['select'] for r in load(source/'plan.json')]:raise ValueError('source partition changed')
    copy_inputs(source,out,rows)
    folder=out/'original';folder.mkdir()
    dump(folder/'plan.json',rows)
    author=meshes(source/'model/all.glb')
    _,ids=partition(out/'inventory',out/'plan.json')
    parts={n:i for i,r in enumerate(rows) for n in r['units']}
    layers={i:name for name,v in load(out/'layers.json').items() for i in v}
    labels=[];geometry={};scene=tr.Scene();back=tr.Scene()
    blocks=ET.parse(save).find('Blocks')
    counts=Counter(q.get('id') for q in blocks)
    skins=ET.Element('Blocks')
    for b in blocks:
        if b.get('id') in ('71','72','73'):skins.append(b)
    ET.ElementTree(skins).write(folder/'skins.blocks.xml',encoding='utf-8')
    locks=verify(source,rows,ids,author,source/'model/all.glb')
    track_delta={};max_error=0
    for (k,item),(guid,sp) in zip(records.items(),read_bsg(save),strict=True):
        if sp.thickness!=10:raise ValueError('thickness')
        a,b=checked(sp),checked(Spec(**item['spec']))
        err=float(abs(a.mesh()[0]-b.mesh()[0]).max())
        if err>1e-6:raise ValueError('companion mismatch '+k)
        max_error=max(err,max_error)
        i=parts[k];labels.append(dict(node=k,zone=rows[i]['name'].split()[0],layer=layers[i],kind=item['kind'],color=0))
        m=sample(sp,f)
        if m.volume<0:m.invert()
        if not m.is_volume and item['kind']=='prism3':m=straight_triangle(sp,f,m)
        if not m.is_volume:raise ValueError('invalid skin '+k)
        back.add_geometry(m,node_name=k,geom_name=k)
        if str(i) in load(out/'track-baseline.json'):
            orig=author[k]
            if item['kind']!='prism4' or item['curved_edges']:raise ValueError('track shape')
            # Historical exports inset alternating inner edges. Retain all real game coordinates.

            u,n=a.grid()
            step=a.linear.astype(float)@n[0,0].astype(float)*a.h
            q=np.array(sp.nodes);corners=np.vstack([q+step,q-step])/f
            side=np.sign(corners[:,0].mean())
            def rim(v,sign):
                v=v[np.argsort(v[:,0]*side*sign)[-4:]]
                return v[np.lexsort((v[:,1].round(5),v[:,2].round(5)))]
            front=rim(orig.vertices,1)-rim(corners,1)
            backdiff=rim(orig.vertices,-1)-rim(corners,-1)
            if max(abs(front).max(),abs(backdiff[:,1:]).max())>1e-5:raise ValueError('outer or profile changed')
            track_delta[k]=float(abs(backdiff[:,0]).max())
        scene.add_geometry(m,node_name=k,geom_name=k);geometry[k]=m
    scene.export(folder/'all.glb');back.export(folder/'readback.glb')
    data['glb_sha256']=digest(folder/'all.glb')
    dump(folder/'skins.json',data);dump(folder/'units.json',labels)
    dump(out/'track-inner.json',track_delta)
    report=dict(save=digest(save),counts=dict(counts),source=digest(source/'input/mesh.npz'),tracks={k:len(v) for k,v in locks.items()},max_error=max_error)
    dump(out/'origin.json',report);print(out,report,flush=True)
if __name__=='__main__':stage(*map(Path,sys.argv[1:]))
