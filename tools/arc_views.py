"""Independent source vs save, same orthographic turret views chosen by raw face normals."""
import numpy as np,trimesh as tr,sys
from scipy.spatial import cKDTree
from autoview import select,unit,frame
from hybridfit.ray import engine,cast
from relief import load,dump,Path,partition,meshes
def validate(p,out):
    raw=np.load(p/'input/mesh.npz')
    rows,ids=partition(p/'inventory',p/'plan.json')
    layers=load(p/'layers.json')
    report=load(out/'report.json')
    shell={k for g in report['before'] for k in g['chain']}
    idx=[i for i,r in enumerate(rows) if shell.intersection(r['units'])]
    tri=raw['v'][raw['f'][np.isin(ids,idx)]]
    axis,warnings=frame(raw['v'][raw['f']])
    dirs=select(tri,axis,'arc-check',count=6)
    m=tr.Trimesh(raw['v'],raw['f'],process=False)
    scene=[m]+[tr.util.concatenate(list(meshes(d/'readback.glb').values())) for d in [p/'original',out/'candidate' if report['status']!='unchanged' else p/'original']]
    trees=list(map(engine,scene))
    pts=tri.reshape(-1,3);lo,hi=pts.min(0),pts.max(0)
    C=(lo+hi)/2;step=np.max(hi-lo)/220;span=m.scale
    clouds=[[],[],[]];views=[]
    for n in dirs:
        x=unit(np.cross(n,np.eye(3)[np.argmin(abs(n))]));y=np.cross(n,x)
        u,v=np.array([np.max(abs((pts-C)@t)) for t in [x,y]])+step
        a,b=np.meshgrid(np.arange(-u,u,step),np.arange(-v,v,step))
        for sign in [1.,-1.]:
            origins=C+n*span*sign+np.outer(a.ravel(),x)+np.outer(b.ravel(),y)
            direction=np.broadcast_to(-sign*n,origins.shape).copy()
            all_pts=[cast(tree,origins,direction) for tree in trees]
            hit=[np.isfinite(q[:,0]) for q in all_pts]
            for c,q,k in zip(clouds,all_pts,hit):c.append(q[k])
            views.append(dict(eye=n*sign,iou=[(hit[0]&k).sum()/(hit[0]|k).sum() for k in hit[1:]]))
    src,before,after=[np.vstack(c) for c in clouds]
    def score(x):
        samples=[]
        for a,b in [(src,x),(x,src)]:
            sel=a[((a>=lo)&(a<=hi)).all(1)]
            dist=cKDTree(b).query(sel,workers=2)[0]
            samples.append([dist.mean(),np.quantile(dist,.95)])
        return np.mean(samples,axis=0)
    data=dict(views=views,step=step,bounds=[lo,hi],warnings=warnings,before=score(before),after=score(after),iou=np.mean([v['iou'] for v in views],axis=0))
    data['review']=[name for name,b,a in zip(('mean','p95'),data['before'],data['after']) if a>b]
    if data['iou'][1]<data['iou'][0]:data['review'].append('outline')
    data['preserve_input']=bool(data['review']) or report['status']=='unchanged'
    dump(out/'views.json',data);print(out,data['before'],data['after'],data['iou'])
if __name__=='__main__':validate(*map(Path,sys.argv[1:]))
