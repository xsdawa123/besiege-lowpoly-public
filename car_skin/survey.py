"""Measure a Wavefront mesh. All measurement files use author-space millimetres."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import numpy as np
from PIL import Image, ImageDraw
from preview import unit, read_mesh, draw, project, VIEWS
from skin import rotated, Surface, read_bsg

def axis(s):
    if s not in ('+X','+Y','+Z','-X','-Y','-Z'):
        raise ValueError('Expected signed axis, e.g. --front=-Z')
    return np.eye(3)['XYZ'.index(s[1])] * (1 if s[0]=='+' else -1)

def read_obj(path, front, up, unit_mm=1000., origin=(0,0,0), omit=None):
    a,b=axis(front),axis(up)
    if a@b or not unit_mm>0:
        raise ValueError('Use perpendicular axes and positive millimetres per unit')
    names=['','','']
    xyz=[]
    tris=defaultdict(list)
    exclude=re.compile(omit,re.I) if omit else None
    with Path(path).open(encoding='utf-8-sig',errors='replace') as f:
        for row,line in enumerate(f,1):
            words=line.partition('#')[0].split()
            if not words:
                continue
            op,*args=words
            if op=='v':
                xyz.append([float(v) for v in args[:3]])
            if op in ('o','g','usemtl'):
                names[('o','g','usemtl').index(op)]=' '.join(args)
            if op=='f':
                if exclude and exclude.search(' '.join(names)):
                    continue
                t=[int(v.split('/')[0]) for v in args]
                if len(t)<3 or any(i==0 or abs(i)>len(xyz) for i in t):
                    raise ValueError(f'Invalid face on line {row}')
                t=[i-1 if i>0 else len(xyz)+i for i in t]
                tris[tuple(names)].extend((t[0],i,j) for i,j in zip(t[1:],t[2:]))
    if not tris:
        raise ValueError('No faces selected')
    coords=(np.asarray(xyz)-origin) @ np.stack([np.cross(b,a),b,-a]).T * unit_mm
    if not np.isfinite(coords).all():
        raise ValueError('Invalid OBJ coordinates')
    return coords,tris

def split(xyz,groups):
    """Weld within each object/group/material to join seams. Check touching islands."""
    for names,faces in groups.items():
        v=np.unique(xyz[faces].round(5).reshape(-1,3),axis=0,return_inverse=True)
        p,tri=v[0],v[1].reshape(-1,3)
        root=list(range(len(p)))
        def find(i):
            while i!=root[i]:
                root[i]=root[root[i]]
                i=root[i]
            return i
        for i,j,k in tri.tolist():
            r=find(i)
            root[find(j)]=r
            root[find(k)]=r
        parts=defaultdict(list)
        for f in tri.tolist():
            parts[find(f[0])].append(f)
        for fs in sorted(parts.values(),key=len,reverse=True):
            ids=np.unique(fs)
            edges=Counter(tuple(sorted(e)) for f in fs for e in zip(f,f[1:]+f[:1]))
            rim=sorted({i for e,n in edges.items() if n==1 for i in e})
            yield names,p[ids],p[rim],len(fs)

def section(tri,dim,pos):
    # Intersect the non-coplanar triangle edges, keeping the two endpoints together.
    d=tri[:,:,dim]-pos
    valid=(d.min(1)<=0)&(d.max(1)>0)
    p,d=tri[valid],d[valid]
    if not len(p):
        return np.empty((0,6))
    e=np.roll(p,-1,axis=1)
    delta=np.roll(d,-1,axis=1)
    i,j=np.where((d<=0)!=(delta<=0))
    w=d[i,j]/(d[i,j]-delta[i,j])
    return (p[i,j]+w[:,None]*(e[i,j]-p[i,j])).reshape(-1,6)

def boundary(spec,scale):
    s=Surface(spec)
    m=s.machine(s.grid()[0])
    q=np.vstack([m[0,:-1],m[:-1,-1],m[-1,:0:-1],m[:0:-1,0]])
    return q[:,[2,1,0]]*[1,1,-1]*1000/scale

def offsets(points,ring):
    a=ring[None]
    d=np.roll(a,-1,axis=1)-a
    t=np.clip(((points[:,None]-a)*d).sum(2)/np.maximum((d*d).sum(2),1.e-12),0,1)
    err=a+d*t[:,:,None]-points[:,None]
    return err[np.arange(len(points)),np.argmin((err**2).sum(2),axis=1)]

def run(args):
    out=Path(args.output)
    out.mkdir(exist_ok=True,parents=True)
    v,g=read_obj(args.obj,args.front,args.up,args.unit_mm,args.origin,args.omit)
    tri=v[np.vstack(list(g.values()))]
    if args.scale<=0 or args.width<100:
        raise ValueError('Expected positive scale and at least 100 pixels')
    report=dict(front=args.front,up=args.up,origin=args.origin,unit_mm=args.unit_mm,
                scale=args.scale,omit=args.omit,triangles=len(tri),
                min_mm=tri.min((0,1)).tolist(),max_mm=tri.max((0,1)).tolist())
    rims={}
    with (out/'components.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('id object group material points triangles rim minX minY minZ maxX maxY maxZ'.split())
        for i,(names,p,r,n) in enumerate(split(v,g)):
            wr.writerow([i,*names,len(p),n,len(r),*p.min(0),*p.max(0)])
            if len(r):
                rims[str(i)]=r
    np.savez_compressed(out/'rims.npz',**rims)
    for cut in args.cut:
        axis_name,value=cut.split('=')
        idx='xyz'.index(axis_name.lower())
        pos=float(value)
        np.savetxt(out/f'cut-{idx}-{pos:g}.csv',section(tri,idx,pos),
                   fmt='%.5f',delimiter=',',header='x1,y1,z1,x2,y2,z2',comments='')
    if args.pane:
        if not args.save:
            raise ValueError('Use --pane with --save')
        surfaces=list(read_bsg(args.save))
        report['panes']={}
        for pair in args.pane:
            i,j=pair.split('=')
            points=rims[i]
            ring=boundary(surfaces[int(j)][1],args.scale)
            dist=np.linalg.norm(offsets(points,ring),axis=1)
            report['panes'][pair]=dict(samples=len(dist),rms_mm=float(np.mean(dist**2)**.5),
                max_mm=float(dist.max()),worst_mm=points[dist.argmax()].tolist())
    if not args.measure_only:
        p=rotated(tri)*(args.scale/1000)
        vn=unit(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]))
        src=(p,np.repeat(vn[:,None],3,axis=1),np.full((len(p),3),185.))
        dst=read_mesh(args.save) if args.save else None
        views=args.views
        w=args.width
        h=round(w*.59)
        canvas=Image.new('RGB',(w*(2 if dst else 1),len(views)*(h+24)),(32,42,51))
        label=ImageDraw.Draw(canvas)
        report['views']={}
        for i,name in enumerate(views):
            frame=project(np.vstack([p,dst[0]]) if dst else p,name,w,h)[2]
            y=i*(h+24)
            im,z,_=draw(src,name,w,h,frame,True)
            canvas.paste(im,(0,y+24))
            label.text((12,y+5),'OBJ   /   '+name,fill='white')
            if dst:
                im,d,_=draw(dst,name,w,h,frame,args.clay)
                canvas.paste(im,(w,y+24))
                union=np.isfinite(z)|np.isfinite(d)
                common=np.isfinite(z)&np.isfinite(d)
                iou=float(common.sum()/max(union.sum(),1))
                dz=abs(z[common]-d[common])*1000/args.scale
                q=list(np.percentile(dz,[50,90])) if len(dz) else [None,None]
                report['views'][name]=dict(iou=iou,p50_mm=q[0],p90_mm=q[1])
                label.text((w+12,y+5),f'BSG   /   {name}   /   silhouette {iou:.2%}',fill='white')
        canvas.save(out/('comparison.png' if dst else 'source.png'))
    info=json.dumps(report,indent=2)
    (out/'report.json').write_text(info,encoding='utf-8')
    print(info)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('obj')
    p.add_argument('output')
    p.add_argument('--front',required=True)
    p.add_argument('--up',required=True)
    p.add_argument('--origin',nargs=3,type=float,default=(0,0,0))
    p.add_argument('--unit-mm',type=float,default=1000)
    p.add_argument('--scale',type=float,default=2.)
    p.add_argument('--width',type=int,default=640)
    p.add_argument('--omit',help='regular expression matching object/group/material')
    p.add_argument('--cut',action='append',default=[],help='e.g. --cut y=450')
    p.add_argument('--pane',action='append',default=[],help='component_id=skin_index, zero based')
    p.add_argument('--save')
    p.add_argument('--views',nargs='+',choices=VIEWS,default=['front','rear','side','nose','tail','top'])
    p.add_argument('--clay',action='store_true')
    p.add_argument('--measure-only',action='store_true')
    run(p.parse_args())
