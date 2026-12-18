# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Local assembly checks. Sample the front surface in a shared orthographic frame."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy import ndimage
from PIL import Image

def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def project(tri,c):
    # col and row specify the increasing image directions. The eye is row cross col.
    col,row=np.array([c['col'],c['row']],float)
    if not np.allclose(np.array([col,row])@np.array([col,row]).T,np.eye(2),atol=1e-6):
        raise ValueError('Non-orthonormal frame')
    nx,ny=c['size']
    step=c['step']
    if min(nx,ny,step,c['tolerance'],c['min_span'])<=0 or nx*ny>16000000:
        raise ValueError('Invalid dimensions or tolerance')
    pts=(tri-np.array(c['origin']))@np.array([col,row,np.cross(row,col)]).T
    if not np.isfinite(pts).all():raise ValueError('Invalid coordinates')
    pts[:,:,:2]=pts[:,:,:2]/step-.5
    lo=np.ceil(pts[:,:,:2].min(axis=1)-1e-7).astype(int).clip([0,0],[nx,ny])
    hi=(np.floor(pts[:,:,:2].max(axis=1)+1e-7).astype(int)+1).clip([0,0],[nx,ny])
    out=np.full((ny,nx),-np.inf)
    for i in np.flatnonzero((hi>lo).all(axis=1)):
        (x,y,h),p,q=pts[i]
        u,v,a=p-pts[i,0]
        s,t,b=q-pts[i,0]
        det=u*t-v*s
        if abs(det)<1.e-10:continue
        l,k=lo[i]
        r,j=hi[i]
        dx=np.arange(l,r)-x
        dy=np.arange(k,j)[:,None]-y
        f=(dx*t-dy*s)/det
        g=(dy*u-dx*v)/det
        region=out[k:j,l:r]
        inside=(f>=-1e-8)&(g>=-1e-8)&(f+g<=1+1e-8)
        np.maximum(region,h+a*f+b*g,out=region,where=inside)
    return out

def compare(a,b,c):
    ref=np.isfinite(a)
    hit=np.isfinite(b)
    if not ref.any():raise ValueError('Empty source window '+c['name'])
    result={'name':c['name'],'samples':int(ref.sum()),'flags':[]}
    image=np.full((*ref.shape,3),[23,38,47],np.uint8)
    image[ref&hit]=[135,160,157]
    masks={'missing':ref&~hit,'deep':ref&hit&(b<a-c['tolerance']),
           'extra':hit&~ref,'high':ref&hit&(b>a+c['tolerance'])}
    for key,mask,color in zip(masks,masks.values(),[(255,83,61),(255,177,57),(39,176,255),(169,115,255)]):
        image[mask]=color
        result[key]=int(mask.sum())
    for key,mask in [('loss',masks['missing']|masks['deep']),('fill',masks['extra']|masks['high'])]:
        regions=ndimage.find_objects(ndimage.label(mask,np.ones((3,3)))[0])
        boxes=[]
        for y,x in regions:
            span=max(y.stop-y.start,x.stop-x.start)*c['step']
            if span>=c['min_span']:boxes.append([x.start,y.start,x.stop,y.stop])
        if boxes:result['flags'].append(key)
        result[key+'_boxes']=boxes
    # Compare the depth of a channel relative to both flanks at each row.
    if 'channel' in c:
        def profile(z):
            spans=c['channel']['columns']
            if len(spans)!=3 or any(not (0<=l<r<=z.shape[1]) for l,r in spans):
                raise ValueError('Specify three valid column intervals')
            left,mid,right=[np.median(z[:,l:r],axis=1) for l,r in spans]
            with np.errstate(invalid='ignore'):
                return (left+right)*.5-mid
        p,q=profile(a),profile(b)
        if not np.isfinite(p).all():raise ValueError('Incomplete source profile')
        good=np.isfinite(q)
        result['channel_src']=float(np.median(p))
        result['channel_dst']=float(np.median(q[good])) if good.any() else None
        err=float(np.quantile(abs(q-p),.95)) if good.all() else None
        result['channel_error_p95']=err
        if err is None or err>c['channel']['max_error']:result['flags'].append('channel')
    return result,image

def run(folder,config,dest):
    checks=read(config)
    if not isinstance(checks,list) or not checks:raise ValueError('Empty interface plan')
    dest.mkdir(parents=True,exist_ok=True)
    result=[]
    for i,c in enumerate(checks):
        chunks={'src':[],'dst':[]}
        if not c['parts']:raise ValueError('No parts assigned')
        for k in sorted(set(c['parts'])):
            with np.load(folder/f'{int(k)}.npz') as mesh:
                for tag in chunks:chunks[tag].append(mesh[tag].reshape(-1,3,3))
        a,b=[project(np.concatenate(group),c) for group in chunks.values()]
        report,im=compare(a,b,c)
        np.savez_compressed(dest/f'{i}.npz',src=a,dst=b)
        Image.fromarray(im).save(dest/f'{i}.png')
        result.append(report)
        print(report['name'], 'flags', report['flags'], 'missing/deep/extra/high', report['missing'],report['deep'],report['extra'],report['high'], 'channel',report.get('channel_dst'))
    (dest/'results.json').write_text(json.dumps({'config':hashlib.sha256(config.read_bytes()).hexdigest(),'checks':result},ensure_ascii=False,indent=2),encoding='utf8')
    return any(r['flags'] for r in result)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('config',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--strict',action='store_true')
    args=p.parse_args()
    bad=run(args.folder,args.config,args.out or args.folder/'interfaces')
    if args.strict and bad:raise SystemExit(2)
