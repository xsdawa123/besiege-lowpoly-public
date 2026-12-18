"""Matched lighting with actual separate mesh normals. No across-seam smoothing."""
from seam_save import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

def draw(mesh,norm,cam,light,ny=535,nx=740,span=9.8):
    z=normalized(np.array(cam,float))
    x=normalized(np.cross(z,[0,1,0]))
    y=np.cross(x,z)
    xy=np.indices([ny,nx]).reshape(2,-1).T
    b,a=((xy+.5-[ny/2,nx/2])*span/nx).T
    origins=a[:,None]*x-b[:,None]*y+z*20+np.array([.03,0,.65])
    d=np.broadcast_to(-z,origins.shape).copy()
    p,hit,faces=cast(RayMeshIntersector(mesh),origins,d)
    tri=mesh.faces[faces]
    bary=tr.triangles.points_to_barycentric(mesh.vertices[tri],p[hit])
    n=normalized(np.einsum('ijk,ij->ik',norm[tri],bary))
    L=normalized(x*light[0]+y*light[1]+z*light[2])
    key=np.maximum(n@L,0)[:,None]
    highlight=np.maximum(n@normalized(L+z),0)[:,None]**38
    img=np.tile([.951,.958,.966],(len(xy),1))
    img[hit]=[.12,.155,.23]+key*[.37,.43,.36]+highlight*[.33,.32,.24]
    return img.reshape(ny,nx,3).clip(0,1)

def compare(samples,name):
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    fig,axes=plt.subplots(2,2,figsize=(10.6,8.3),facecolor=(.951,.958,.966))
    for j,(mesh,n,stats) in enumerate(samples):
        for k,(cam,light) in enumerate([([.52,.69,1],[-.76,.8,.42]), ([-1,.49,-.55],[.9,.65,.31])]):
            im=draw(mesh,n,cam,light)
            axes[k,j].imshow(im)
            axes[k,j].axis('off')
            if k==0:axes[k,j].set_title('原版样本 · 10 片' if j==0 else '修订样本 · 16 片',fontproperties=font,fontsize=15,pad=4,color='#162f46')
    fig.text(.5,.023,'Unity 原网格与顶点法线  /  同机位光照模拟  /  未使用游戏材质',ha='center',fontproperties=font,fontsize=11,color='#30455c')
    fig.subplots_adjust(left=.01,right=.99,bottom=.047,top=.93,hspace=.025,wspace=.016)
    fig.savefig(dest/name,dpi=135)

if __name__=='__main__':compare(load_result([original,saved]),'comparison.png')
