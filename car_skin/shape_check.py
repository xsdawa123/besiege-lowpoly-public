"""Read-only shape review. No car templates, part IDs or preselected coordinates."""
from pathlib import Path
import argparse, json, csv, hashlib, re
import numpy as np
from survey import axis,section
from preview import project,raster,unit,read_mesh
from skin import rotated,read_bsg,Surface

def fair(points,axis_id=2):
    """Return through-points for the arcs of one monotonic smooth rail, in mm.
    Monotone cubic in each other coordinate, sampled halfway down each interval.
    Split the list at a true crease. Inspect the actual game arcs after fitting."""
    p=np.array(points,float)
    h=np.diff(p[:,axis_id])
    if not (np.all(h>0) or np.all(h<0)):raise ValueError('split rail at direction change')
    h=np.abs(h)[:,None]
    d=np.diff(p,axis=0)/h
    v=np.zeros_like(p);v[0]=d[0];v[-1]=d[-1]
    if len(d)>1:
        a,b=d[:-1],d[1:];u=2*h[1:]+h[:-1];w=h[1:]+2*h[:-1]
        v[1:-1]=np.divide((u+w)*a*b,u*b+w*a,out=np.zeros_like(a),where=(a*b>0))
        for j,k,t in [(0,1,0),(-1,-2,-1)]:
            cand=d[j]+(d[j]-d[k])*h[j]/(h[j]+h[k])
            v[t]=np.sign(d[j])*np.clip(cand*np.sign(d[j]),0,2*np.abs(d[j]))
    return (p[1:]+p[:-1])/2+h*(v[:-1]-v[1:])/8

def source(path,front='-Z',up='+Y',unit_mm=1000,origin=(0,0,0),with_tags=False,omit=None):
    exclude=re.compile(omit,re.I) if omit else None
    a,b=axis(front),axis(up)
    R=np.stack([np.cross(b,a),b,-a]).T
    if a@b or unit_mm<=0: raise ValueError('Check axes and units')
    groups=['','',''];labels=[tuple(groups)]
    v=[];vn=[];f=[];g=[];tag=[];idx=0
    for line in Path(path).open(encoding='utf-8-sig',errors='replace'):
        fields=line.partition('#')[0].split()
        if not fields:continue
        op,*args=fields
        if op=='v': v.append([float(x) for x in args[:3]])
        elif op=='vn':vn.append([float(x) for x in args[:3]])
        elif op in ('o','g','usemtl'):
            idx+=1
            groups[('o','g','usemtl').index(op)]=' '.join(args)
            labels.append(tuple(groups))
        elif op=='f':
            if exclude and exclude.search(' '.join(groups)):continue
            t=[];n=[]
            for item in args:
                row=item.split('/');i=int(row[0]);j=int(row[2]) if len(row)>2 and row[2] else 0
                t.append(i-1 if i>0 else len(v)+i);n.append(j-1 if j>=0 else len(vn)+j)
            for i in range(1,len(t)-1):
                f.append((t[0],t[i],t[i+1]));g.append((n[0],n[i],n[i+1]));tag.append(idx)
    if not f: raise ValueError("No OBJ faces")
    p=rotated((np.asarray(v)-origin)@R)[np.asarray(f)]*unit_mm
    norm=unit(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]))
    q=np.repeat(norm[:,None],3,axis=1)
    if vn:
        gg=np.array(g);ok=(gg>=0).all(1)
        q[ok]=rotated(np.array(vn)@R)[gg[ok]]
    mesh=p,q,np.array(tag)
    return (mesh,labels) if with_tags else mesh

def model(path,scale,*,with_walls=False):
    p,n,_=read_mesh(path);ids=[];walls=[]
    for i,(_,s) in enumerate(read_bsg(path)):
        surface=Surface(s)
        v,t=surface.mesh();x=v[t]
        good=np.linalg.norm(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]),axis=1)>1e-10
        ids.extend([i]*int(good.sum()))
        if with_walls:
            walls.append(np.flatnonzero(good)>=4*surface.width*surface.height)
    if len(p)!=len(ids):raise ValueError("Read-back face ownership mismatch")
    result=p*1000/scale,n,np.array(ids)
    return (result,np.concatenate(walls)) if with_walls else result

def buf(mesh,cam,w,h,frame):
    p,n,labels=mesh
    q,r,_=project(p,cam,w,h,frame)
    i,d,t=raster(q,w,h);j=i>=0
    u,v=t[j].T
    nn=np.zeros((len(i),3))
    nn[j]=unit(np.einsum('ij,ijk->ik',np.c_[1-u-v,u,v],n[i[j]]))
    nn[nn@r[2]<0]*=-1
    return d.reshape(h,w),nn.reshape(h,w,3),np.where(j,labels[i],-1).reshape(h,w)

def profile(p,y,z):
    s=section(p,1,y).reshape(-1,2,3)
    if not len(s):return np.full(len(z),np.nan)
    a,b=s[:,0],s[:,1]
    with np.errstate(invalid='ignore',divide='ignore'):
        k=(-np.array(z)[:,None]-a[:,0])/(b[:,0]-a[:,0])
        x=a[:,2]+k*(b[:,2]-a[:,2])
    x[~((k>=0)&(k<=1))]=-np.inf
    m=x.max(1);m[~np.isfinite(m)]=np.nan
    return m

def angle(a,b):
    return np.rad2deg(np.arccos(np.clip((a*b).sum(-1),-1,1)))

def review(src,dst,view,meta,w=940,h=520):
    frame=project(src[0],view,w,h)[2]
    d,n,i=buf(src,view,w,h,frame);e,m,j=buf(dst,view,w,h,frame)
    ok=(i>=0)&(j>=0);delta=np.full_like(e,99999);delta[ok]=abs(e[ok]-d[ok])
    rows=[]
    for axis_id in [0,1]:
        k=max(1,round(12*frame[1]))
        def at(arr):return np.roll(arr,k,axis=axis_id),np.roll(arr,-k,axis=axis_id)
        a,b=at(j);x,y=at(i);na,nb=at(n);ma,mb=at(m)
        da,db=at(d);oa,ob=at(delta)
        valid=(a>=0)&(b>=0)&(a!=b)&(x==y)&(x>=0)&(oa<65)&(ob<65)
        with np.errstate(invalid='ignore'):valid&=abs(da-db)<55
        v=angle(na[valid],nb[valid]);u=angle(ma[valid],mb[valid])
        ii=np.minimum(a,b)[valid];jj=np.maximum(a,b)[valid]
        key=ii*10000+jj
        for q in np.unique(key):
            mask=key==q
            if mask.sum()<10:continue
            r,s=divmod(int(q),10000)
            if meta and any(meta[z]['paint']!='body' for z in (r,s)):continue
            names=[meta[z]['name'] if meta else str(z) for z in (r,s)]
            ref=float(np.median(v[mask]));out=float(np.median(u[mask]))
            if abs(ref-out)>8:rows.append((round(out-ref,1),*names,round(ref,1),round(out,1)))
    rows.sort(key=lambda t:-abs(t[0]))
    print(view,'normal delta / part pair / OBJ / BSG',*rows[:8],sep='\n')
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('obj');p.add_argument('save');p.add_argument('out')
    p.add_argument('--omit')
    p.add_argument('--origin',type=float,nargs=3,default=(0,0,0))
    p.add_argument('--front',required=True);p.add_argument('--up',default='+Y')
    p.add_argument('--unit-mm',type=float,default=1000);p.add_argument('--scale',type=float,required=True)
    p.add_argument('--cuts',type=float,nargs='+');p.add_argument('--start',type=float);p.add_argument('--end',type=float)
    p.add_argument('--views',nargs='+',default=['front','side','top','rear'])
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    src=source(a.obj,a.front,a.up,a.unit_mm,a.origin,omit=a.omit);dst=model(a.save,a.scale)
    f=Path(a.save).with_suffix('.parts.json')
    data=json.loads(f.read_text(encoding='utf-8-sig')) if f.is_file() else {}
    meta=data.get('index',[]) if data.get('sha256')==hashlib.sha256(Path(a.save).read_bytes()).hexdigest() else []
    data={v:review(src,dst,v,meta) for v in a.views}
    (out/'pairs.json').write_text(json.dumps(data,indent=2))
    if a.cuts:
        if a.start is None or a.end is None or a.start>=a.end:p.error('cuts require start < end')
        z=np.arange(a.start,a.end+0.1,3.)
        with (out/'sections.csv').open('w',newline='') as f:
            wr=csv.writer(f);wr.writerow(['y','z','src','bsg','outward_mm'])
            for y in a.cuts:
                r=profile(src[0],y,z);t=profile(dst[0],y,z)
                wr.writerows(zip([y]*len(z),z,r.round(1),t.round(1),(t-r).round(1)))
                if not np.isfinite(r-t).any():print(y,'no common segment');continue
                j=np.nanargmax(abs(t-r))
                print('height, z, greatest signed discrepancy',y,z[j],round(t[j]-r[j],1),'P90',round(np.nanpercentile(abs(t-r),90),1))
