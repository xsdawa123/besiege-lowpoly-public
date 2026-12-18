from deliver10 import *
from scipy.ndimage import distance_transform_edt
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
bg=np.array(to_rgb('#f8fafc'))
palette=np.array([to_rgb(c) for c in
                 ['#cd6b37','#e5a437','#13757f','#849ecb','#8c66ad','#b0905d',
                  '#7d9680','#b46b78','#2775ac','#1e9396']])
sp=[s for _,s in read_bsg(bsg)]
m=demo()
shell=assemble(sp)
pid=np.repeat(np.arange(10),[len(Surface(s).mesh()[1]) for s in sp])
objs=[(a,RayMeshIntersector(a)) for a in (m,shell)]


def render(k,orient,paint=False,ny=458,nx=800):
    mesh,tree=objs[k]
    z=normalized(np.array(orient,float))
    x=normalized(np.cross(z,[0,1,0]))
    y=np.cross(x,z)
    xy=np.indices([ny,nx]).reshape(2,-1).T
    b,a=((xy+.5-[ny/2,nx/2])*11.65/nx).T
    origins=a[:,None]*x-b[:,None]*y+z*20+m.bounds.mean(0)
    d=np.broadcast_to(-z,origins.shape).copy()
    _,hit,faces=cast(tree,origins,d)
    n=mesh.face_normals[faces].copy()
    n[n@z<0]*=-1
    key=normalized(.53*z+.72*y-.46*x)
    illum=.39+.48*(n@key)+.13*(n@z)
    img=np.tile(bg,(len(xy),1))
    labels=np.zeros(len(xy),int)
    if paint:
        labels[hit]=pid[faces]+1
        img[hit]=palette[pid[faces]]*(.61+.46*illum[:,None])+.035
    else:
        img[hit]=np.array([.12,.2,.27])+illum[:,None]*[.59,.62,.65]
    assert not (labels.reshape(ny,nx)[[0,-1]]>0).any()
    return img.reshape(ny,nx,3).clip(0,1),labels.reshape(ny,nx)


def profile(mesh):
    out=[]
    for alpha in [.18,.35,.50,.65,.82]:
        z=m.bounds[0,2]+alpha*m.extents[2]
        xy=tr.intersections.mesh_plane(mesh,[0,0,1],[0,0,z]).reshape(-1,3)[:,:2]
        lo,hi=xy.min(0),xy.max(0)
        out.append(dict(z=float(z),width=float(hi[0]-lo[0]),height=float(hi[1]-lo[1]),center=((hi+lo)/2).tolist()))
    return out


if __name__=='__main__':
    fig,axes=plt.subplots(2,2,figsize=(12,7.8),facecolor=bg)
    best={}
    for ax,(k,direction,paint,title) in zip(axes.flat,[
        (0,[1,.49,.43],False,'原模　327,680 个三角面'),
        (1,[1,.49,.43],False,'10 片曲面　存档回读'),
        (1,[1,.24,.58],True,'分片位置　正向斜视'),
        (1,[-1,-.24,-.58],True,'分片位置　反向斜视')]):
        img,labels=render(k,direction,paint)
        ax.imshow(img)
        ax.set_title(title,fontproperties=font,fontsize=14,color='#193a53',pad=2)
        ax.axis('off')
        if paint:
            for id in range(1,11):
                dist=distance_transform_edt(labels==id)
                y,x=np.unravel_index(dist.argmax(),dist.shape)
                if dist[y,x]<21:continue
                if id not in best or dist[y,x]>best[id][0]:
                    best[id]=(dist[y,x],ax,x,y)
    for id,(_,ax,x,y) in best.items():
        ax.text(x,y,str(id),color='#132b42',ha='center',va='center',size=11,weight='bold',
                bbox=dict(boxstyle='circle,pad=.31',facecolor='white',edgecolor='none',alpha=.96))
    print('labels',sorted(best))
    assert len(best)==10
    fig.subplots_adjust(left=.012,right=.988,bottom=.015,top=.942,hspace=.18,wspace=.028)
    fig.savefig(folder/'comparison.png',dpi=145)
    val={'original':profile(m),'ten':profile(shell)}
    print(val)
    (folder/'sections.json').write_text(json.dumps(val,indent=2))
