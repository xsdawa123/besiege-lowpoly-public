"""Orthographic, depth-tested previews generated from actual BSG faces."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from skin import Surface, read_bsg, rotated

VIEWS = dict(front=(1,.60,.90), rear=(-1,.52,-1), side=(0,0,1),
             nose=(1,0,0), tail=(-1,0,0), top=(0,1,0), low=(.48,-.12,1),
             bottom=(0,-1,0), high_rear=(-1,1.1,.45))

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)

def read_mesh(path):
    colors, points, normals, face_colors = {}, [], [], []
    for b in ET.parse(path).iter('Block'):
        if b.get('id')!='73':
            continue
        fields = {e.get('key'):e for e in b.find('Data')}
        rgb = [float(x.text)*255 for x in fields['bmt-hue']]
        if fields['bmt-surfMat'].text=='2':
            rgb = [43,65,82] if float(fields['bmt-tint'].text)>.3 else [143,174,187]
        colors[b.get('guid').lower()] = rgb
    for gid, spec in read_bsg(path):
        surface = Surface(spec)
        xyz, faces = surface.mesh()
        p = xyz[faces]
        normal = np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
        keep = np.linalg.norm(normal,axis=1)>1.e-10
        vn = np.repeat(unit(normal)[:,None],3,axis=1)
        # Skin interiors are smooth. Thickness walls keep their own normals.
        # grid() is local, while mesh() already includes this block's transform.
        # Row-vector normals use the inverse, including nonuniform block scales.
        grid_n = unit(surface.grid()[1].reshape(-1,3) @ surface.inv)
        if np.linalg.det(surface.linear) < 0:
            grid_n = -grid_n
        count = 4*surface.width*surface.height
        vn[:count] = np.vstack([grid_n,-grid_n])[faces[:count]]
        points.append(p[keep])
        normals.append(vn[keep])
        face_colors.extend([colors[gid]]*int(keep.sum()))
    return np.vstack(points),np.vstack(normals),np.asarray(face_colors)

def project(points, view, width, height, frame=None):
    eye=unit(np.array(VIEWS[view] if isinstance(view,str) else view,float))
    right=unit(np.cross([0,1,0],eye)) if abs(eye[1])<.9999 else np.array([1.,0,0])
    basis=np.stack([right,np.cross(right,eye),eye])
    q=points@basis.T
    if frame is None:
        lo,hi=q[:,:,:2].min((0,1)),q[:,:,:2].max((0,1))
        frame=((lo+hi)/2, .92*min(np.array([width,height])/np.maximum(hi-lo,1.e-8)))
    q[:,:,:2]=(q[:,:,:2]-frame[0])*frame[1]+[width/2,height/2]
    return q,basis,frame

def raster(q,w,h):
    # Process bounded batches of candidate pixels, including very long triangles.
    lo=np.maximum(0,np.ceil(q[:,:,:2].min(1)).astype(int))
    hi=np.minimum([w-1,h-1],np.floor(q[:,:,:2].max(1)).astype(int))
    bounds=(hi+1-lo).clip(0)
    start=np.r_[0,np.cumsum(bounds.prod(1))]
    a=q[:,0]
    b,c=q[:,1]-a,q[:,2]-a
    den=b[:,0]*c[:,1]-b[:,1]*c[:,0]
    depth=np.full(w*h,-np.inf)
    visible=np.full(w*h,-1,int)
    weights=np.zeros((w*h,2))
    for base in range(0,start[-1],300000):
        rows=np.arange(base,min(start[-1],base+300000))
        i=start.searchsorted(rows,side='right')-1
        y,x=np.divmod(rows-start[i],bounds[i,0])
        x+=lo[i,0]
        y+=lo[i,1]
        u=x-a[i,0]
        v=y-a[i,1]
        with np.errstate(divide='ignore',invalid='ignore'):
            s=(u*c[i,1]-v*c[i,0])/den[i]
            t=(v*b[i,0]-u*b[i,1])/den[i]
            ok=(s>=-1e-6)&(t>=-1e-6)&(s+t<=1.000001)
        idx=y[ok]*w+x[ok]
        i,s,t=i[ok],s[ok],t[ok]
        z=a[i,2]+s*b[i,2]+t*c[i,2]
        np.maximum.at(depth,idx,z)
        keep=depth[idx]==z
        visible[idx[keep]]=i[keep]
        weights[idx[keep]]=np.column_stack([s[keep],t[keep]])
    return visible,depth,weights

def draw(mesh,view,width,height,frame=None,clay=False):
    points,normals,colors=mesh
    q,r,frame=project(points,view,width,height,frame)
    index,z,uv=raster(q,width,height)
    bg=np.linspace([183,192,203],[239,242,246],height)
    out=np.repeat(bg,width,axis=0).astype('uint8')
    for j in range(0,len(index),100000):
        rows=j+np.flatnonzero(index[j:j+100000]>=0)
        i=index[rows]
        u,v=uv[rows].T
        w=np.stack([1-u-v,u,v],axis=1)
        n=unit(np.einsum('nj,njk->nk',w,normals[i])@r.T)
        n[n[:,2]<0]*=-1
        diffuse=.41+.16*(n@r[:,1])+.54*np.maximum(n@unit(np.array([-.72,-.88,.76])),0)+.09*n[:,2]
        horizon=((2*n*n[:,2:]-[0,0,1])@r[:,1])
        gloss=28*np.exp(-((horizon-.56)/.15)**2)+13*np.exp(-((horizon-.12)/.051)**2)
        rgb=diffuse[:,None]*(185. if clay else colors[i])+gloss[:,None]
        out[rows]=np.clip(rgb,0,255)
    return Image.fromarray(out.reshape(height,width,3)),z.reshape(height,width),frame

def render_save(path, image, view='front', width=1200, clay=False, focus=None, span=900, scale=2.):
    height=round(width*(.39 if view=='side' else .57))
    if width<100 or span<=0 or scale<=0:
        raise ValueError('Check image width, field width and scale')
    frame=None
    if focus is not None:
        centre=rotated(focus)*scale/1000
        r=project(centre.reshape(1,1,3),view,width,height)[1]
        frame=((r@centre)[:2],width*1000/(scale*span))
        height=round(width*.72)
    im,_,_=draw(read_mesh(path),view,width,height,frame=frame,clay=clay)
    im.save(image)
    return Path(image)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('save')
    ap.add_argument('png')
    ap.add_argument('--view',choices=VIEWS,default='front')
    ap.add_argument('--width',type=int,default=1200)
    ap.add_argument('--clay',action='store_true')
    ap.add_argument('--focus',nargs=3,type=float,metavar=('X','Y','Z'))
    ap.add_argument('--span',type=float,default=900)
    ap.add_argument('--scale',type=float,default=2.)
    args=ap.parse_args()
    render_save(args.save,args.png,args.view,args.width,args.clay,args.focus,args.span,args.scale)
