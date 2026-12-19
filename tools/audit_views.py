# Besiege LowPoly | Copyright (c) 2026 xsd
"""Matched orthographic contact sheets from the exact meshes, plus a silhouette diagnostic."""
import argparse
from pathlib import Path
import numpy as np
import trimesh as tr
from PIL import Image, ImageDraw, ImageFont
from autoview import unit
from hybridfit.codec import load, dump
from optics import raw_mesh
from parts import digest

class Raster:
    def __init__(self, objects, size, corners=None):
        import moderngl as gl
        self.ctx = ctx = gl.create_standalone_context()
        ctx.enable(gl.DEPTH_TEST)
        self.fb = ctx.simple_framebuffer(size,components=4)
        self.program = ctx.program(vertex_shader="""#version 330
            in vec3 a; in vec3 n;
            uniform mat3 axes;
            uniform vec3 center, magnify;
            out vec3 normal;
            void main() {
              gl_Position=vec4(((a-center)*axes)*magnify,1.0);
              normal=n*axes;
            }""",fragment_shader="""#version 330
            in vec3 normal;
            out vec4 color;
            void main() {
              vec3 v=normalize(normal);
              if (v.z<0.) v=-v;
              float intensity=.51+.38*max(0.,dot(v,normalize(vec3(-.48,.73,.5))))+.11*v.z;
              color=vec4(vec3(.695,.768,.792)*intensity,1.);
            }""")
        self.items=[]
        for i,m in enumerate(objects):
            normals=None if corners is None else corners[i]
            if normals is None:
                normals=np.repeat(m.face_normals[:,None],3,axis=1)
            data=np.concatenate([m.triangles,normals],axis=2)
            self.items.append(ctx.simple_vertex_array(self.program,ctx.buffer(data.astype('f').tobytes()),'a','n'))

    def draw(self,axes,center,scale):
        import cv2
        w,h=self.fb.size
        self.fb.use()
        self.program['center'].value=tuple(center)
        self.program['axes'].write(axes.astype('f').tobytes())
        self.program['magnify'].value=tuple(scale)
        images=[];masks=[]
        for item in self.items:
            self.fb.clear(0,0,0,0)
            item.render()
            rgb=np.frombuffer(self.fb.read(components=4),dtype=np.uint8).reshape(h,w,4)[::-1]
            z=np.frombuffer(self.fb.read(attachment=-1,components=1,dtype='f4'),np.float32).reshape(h,w)[::-1].copy()
            mask=rgb[:,:,3]>0
            masks.append(mask)
            occlusion=np.zeros(z.shape,np.float32)
            for distance in [2,6,14,29]:
                for dx,dy in [(distance,0),(0,distance),(distance,distance),(distance,-distance)]:
                    diff=z-(np.roll(z,(dy,dx),(0,1))+np.roll(z,(-dy,-dx),(0,1)))*.5
                    occlusion+=np.clip(diff*1500/distance,0,1)
            out=rgb[:,:,:3]*np.maximum(.58,1.-cv2.GaussianBlur(occlusion,(5,5),.9)[:,:,None]*.036)
            out[~mask]=(239,243,244)
            images.append(Image.fromarray(out.astype('uint8')))
        a,b=masks
        diff=np.full((h,w,3),[239,243,244],np.uint8)
        diff[a&b]=[128,148,154];diff[a&~b]=[214,72,38];diff[b&~a]=[0,129,195]
        return images+[Image.fromarray(diff)]


def board(project,model,report,dest,width=720,edges=False,transition=None,shaded=False,jump=None,cut=None):
    scan_path=Path(report).with_name('flowlines.json')
    report=load(report)
    saved = report.get('save')
    expected = saved['readback'] if saved else report['input_hashes'][2]
    if digest(model)!=expected or 'status' not in report:
        raise ValueError('Need a completed audit for this preview')
    if report.get('geometry_hash')!=digest(project/'input/mesh.npz'):
        raise ValueError('Different source mesh')
    src=raw_mesh(project)
    corners=None
    if saved:
        from shading import boundary_samples
        scene = tr.load_scene(model,process=False)
        records = saved['skins']
        geo = {k:scene.geometry[scene.graph[k][1]] for k in records}
        cand = tr.util.concatenate(list(geo.values()))
        if shaded or jump is not None or cut is not None:
            corners = [None,boundary_samples(geo,records)[0]]
    elif shaded or jump is not None or cut is not None:
        from shading import boundary_samples
        from residual import readback
        folder=Path(model).parent
        if [digest(folder/k) for k in ('skins.json','skins.blocks.xml')]!=report['input_hashes'][:2]:
            raise ValueError('Stale surface inputs')
        parts,names=readback(folder)
        cand=tr.util.concatenate(parts)
        corners=[None,boundary_samples(dict(zip(names,parts,strict=True)),load(folder/'skins.json')['records'])[0]]
    else:
        cand=tr.load(model,force='mesh',process=False)
    meshes=[src,cand]
    h=int(width*.64)
    raster=Raster(meshes,(width*2,h*2),corners)
    r=report['regions']['all']
    views=np.array([v['eye'] for v in r['views']])
    eye=views[np.argmax(views@unit([.82,.66,.83]))]
    data=load(dest.with_suffix('.views.json')) if dest.with_suffix('.views.json').exists() else []
    if cut is not None:
        from seam_profiles import trace, continuous, classify, X
        from hybridfit.ray import engine
        scan=load(scan_path)
        if (scan['input_hashes']!=report['input_hashes'] or scan['geometry_hash']!=report['geometry_hash']
                or scan.get('additional_hashes')!=report.get('additional_hashes')):
            raise ValueError('Cut scan does not match the audit')
        runs=scan['cuts']['runs']
        if not 0<=cut<len(runs) or not np.array_equal(scan['cuts']['offsets'],X):
            raise ValueError('Unknown cut index or sampling scheme')
        row=runs[cut]
        point,normal,cross=(np.asarray(row[k]) for k in ('point','normal','across'))
        frames=tuple(x[None] for x in (point,normal,cross,np.asarray(row['radius'])))
        trees=[engine(mesh) for mesh in meshes]
        owners=np.repeat(np.arange(len(parts)),[len(m.faces) for m in parts])
        distance=1.5*max(m.scale for m in meshes)
        data=[]
        for tilt in (0.,-.45,.45):
            original,_=trace(trees[0],frames,distance,tilt=tilt)
            profile,who=trace(trees[1],frames,distance,owners,tilt)
            if (not continuous(original)[0] or not classify(profile)[0][0] or
                    [names.index(k) for k in row['parts']]!=who[0,[0,-1]].tolist()):
                continue
            eye=unit(normal+tilt*np.cross(normal,cross))
            radius=1.6*row['radius']
            data.append(dict(name=' / '.join(row['parts']),eye=eye,bounds=[point-radius,point+radius]))
        if not data:
            raise ValueError('Cannot reproduce cut from the saved frames')
        dump(dest.with_suffix('.focus.json'),data)
    if jump is not None or transition is not None:
        scan=load(scan_path)
        if (scan['input_hashes']!=report['input_hashes'] or scan['geometry_hash']!=report['geometry_hash']
                or scan.get('additional_hashes')!=report.get('additional_hashes')):
            raise ValueError('Transition scan does not match the audit')
        risks=scan['risks'] if jump is None else scan['shading']['jumps']
        if jump is not None:
            transition=jump
        if not 0<=transition<len(risks):
            raise ValueError('Unknown transition index')
        r=risks[transition]
        point,normal,cross=(np.asarray(r[k]) for k in ('point','normal','across'))
        radius=max(5*r['radius'],.22*r['span'])
        from hybridfit.ray import engine,cast
        # Reject grazing views that hit a different component in front of
        # the original peak. Use the same selected view on both meshes.
        trees=[engine(mesh) for mesh in meshes]
        strip=point+np.linspace(-1,1,5)[:,None]*r['radius']*cross
        if jump is not None:
            targets=[cast(tree,strip+normal*m.scale*1.5,np.tile(-normal,(5,1)))
                     for m,tree in zip(meshes,trees)]
        else:
            targets=[strip+np.asarray(r[f+'_profile'])[:,None]*normal for f in ('source','candidate')]
        data=[]
        for sign in (0,1,-1):
            options=[normal] if not sign else [
                unit(normal+sign*x*cross+y*np.cross(normal,cross))
                for x in (1.8,1.25,.85,.5,.25,.1) for y in (0.,.37,-.37)]
            eyes=np.asarray(options)
            visible=np.ones(len(eyes),bool)
            for mesh,tree,target in zip(meshes,trees,targets):
                origins=target[None,:,:]+eyes[:,None,:]*mesh.scale*1.5
                hits=cast(tree,origins.reshape(-1,3),np.repeat(-eyes,5,axis=0))
                error=np.linalg.norm(hits.reshape(origins.shape)-target[None,:,:],axis=2)
                visible &= (error<.15*r['radius']+mesh.scale*1.e-6).all(axis=1)
            if visible.any():
                data.append(dict(name=r['part'],eye=eyes[visible][0],bounds=[point-radius,point+radius]))
        if not data:
            raise ValueError('No mutual view of the peak. Isolate the affected parts.')
        dump(dest.with_suffix('.focus.json'),data)
    if not data:
        # Orient in source axes for a high view and opposite low view.
        first=unit(eye+[.4,.5,.15])
        data=[{'eye':first},{'eye':unit([first[0],-.48,-first[2]])},
              {'eye':views[np.argmin([v['iou'] for v in r['views']])]}]
        for label,q in report['regions'].items():
            if not q['primary'] or label=='all':continue
            v=min(q['views'],key=lambda t:t['iou'])
            data.append(dict(eye=v['eye'],bounds=q['bounds'],name=label))
    columns=3 if edges else 2
    page=Image.new('RGB',(columns*(width+6)+6,(h+6)*len(data)+60),'#e2e9ec')
    title=ImageDraw.Draw(page)
    try:font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
    except OSError:font=ImageFont.load_default()
    for i,label in enumerate(['原始网格','蒙皮回读','红色缺失  /  蓝色超出'][:columns]):
        title.text(((width+6)*(i+.5),27),label,font=font,anchor='mm',fill='#243a48')
    cams=[]
    for j,v in enumerate(data):
        n=unit(v['eye'])
        right=unit(np.cross([0,1,0] if abs(n[1])<.965 else [0,0,1],n))
        up=np.cross(n,right)
        basis=np.array([right,up,n])
        if 'bounds' in v:
            lo,hi=np.asarray(v['bounds'])
            points=tr.bounds.corners(np.array([lo,hi]))
        else:points=src.vertices
        xy=points@basis.T
        C=(xy.max(0)+xy.min(0))*.5@basis
        multiplier=1.88/max(np.ptp(xy[:,0]),np.ptp(xy[:,1])*width/h)
        scale=[multiplier,multiplier*width/h,-.74/src.scale]
        cams.append(dict(eye=n,center=C,magnify=scale,name=v.get('name','global')))
        for i,pic in enumerate(raster.draw(basis,C,scale)[:columns]):
            page.paste(pic.resize((width,h),Image.Resampling.LANCZOS),(6+(width+6)*i,56+(h+6)*j))
    page.save(dest,quality=95)
    dump(dest.with_suffix('.cameras.json'),cams)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['project','model','report','dest']:p.add_argument(name,type=Path)
    p.add_argument('--width',type=int,default=720)
    p.add_argument('--edges',action='store_true')
    p.add_argument('--shaded',action='store_true',help='Show reconstructed split vertex normals')
    focus=p.add_mutually_exclusive_group()
    focus.add_argument('--cut',type=int,help='Index in cuts.runs, reproduce visible normal and oblique views')
    focus.add_argument('--jump',type=int,help='Index in shading.jumps, implies --shaded')
    focus.add_argument('--transition',type=int,help='Zero-based risk index, generate three local views')
    board(**vars(p.parse_args()))
