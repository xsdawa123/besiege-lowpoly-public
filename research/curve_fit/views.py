"""Orthographic depth rays through the synthesized shell (including side walls)."""
from experiment import *
from collections import defaultdict
from matplotlib import use
use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

dest=HERE/'results'
def inspect_seams(specs):
    pairs=defaultdict(list)
    for sp in specs:
        s=Surface(sp)
        pts=s.machine(s.grid()[0])
        for i,strip in enumerate([pts[0],pts[:,-1],pts[-1,::-1],pts[::-1,0]]):
            a=tuple(sp.nodes[i])
            b=tuple(sp.nodes[(i+1)%4])
            pairs[tuple(sorted((a,b)))].append(strip if a<b else strip[::-1])
    def polyline(strip):
        return np.stack([np.interp(np.linspace(0,1,201),np.linspace(0,1,len(strip)),v)
                         for v in strip.T],axis=1)
    errors=[]
    for pair in pairs.values():
        if len(pair)==2:
            errors.append(float(np.linalg.norm(polyline(pair[0])-polyline(pair[1]),axis=1).max()))
    return dict(paired=len(errors),open_boundaries=sum(len(p)!=2 for p in pairs.values()),
                over_001=sum(v>.001 for v in errors),max_gap=max(errors,default=0))

def view(objs,orientation,shape=(190,190),span=12.8,render=False):
    z=normalized(np.array(orientation,float))
    x=normalized(np.cross(z,[0,1,0] if abs(z[1])<.95 else [0,0,1]))
    y=np.cross(x,z)
    pix=np.indices(shape).reshape(2,-1).T
    b,a=((pix+.5-np.array(shape)/2)*span/shape[1]).T
    starts=a[:,None]*x-b[:,None]*y+z*20
    d=np.broadcast_to(-z,starts.shape).copy()
    ref=None
    scores=[]
    images=[]
    for mesh,engine in objs:
        q,k,faces=cast(engine,starts,d)
        mask=np.isfinite(q[:,0])
        if ref is None:
            ref=mask
            truth=q
        else:
            both=mask&ref
            delta=np.linalg.norm(q[both]-truth[both],axis=1)
            scores.append(dict(iou=float(both.sum()/(ref|mask).sum()),
                depth95=float(np.quantile(delta,.95)),over_one=int((delta>1).sum())))
        if render:
            light=normalized(.55*z+.65*y-.45*x)
            n=mesh.face_normals[faces].copy()
            n[n@z<0]*=-1
            intensity=np.clip(.35+.52*(n@light)+.13*(n@z),0,1)
            img=np.zeros((len(starts),3))+[.975,.978,.984]
            img[k]=np.array([.09,.18,.27])+np.outer(intensity,[.67,.69,.67])
            images.append(img.reshape(*shape,3))
    return scores,images

if __name__=='__main__':
    m=demo()
    fitted=[s for _,s in read_bsg(dest/'CurvedShell_54.bsg')]
    meshes=[m,assemble(panels(controls(m,3,False),0)),assemble(fitted)]
    objs=[(mesh,RayMeshIntersector(mesh)) for mesh in meshes]
    report={'seams':inspect_seams(fitted),'views':[]}
    for src in ['straight','curved']:
        specs=[Spec(**s) for s in json.loads((dest/(src+'.json')).read_text())]
        report['turret4_'+src]=inspect_seams(specs)
    for direction in [[1,0,0],[0,1,0],[0,0,1],[-1,0,0],[0,-1,0],[0,0,-1],
                      [1,.54,.61],[-.8,.79,.5],[1,-.58,.96],[-.51,-.96,-1]]:
        result,_=view(objs,direction,shape=(288,288))
        report['views'].append(dict(orientation=direction,straight=result[0],curved=result[1]))
    print(report)
    (dest/'view_stats.json').write_text(json.dumps(report,indent=2))
    font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    bg=(.975,.978,.984)
    fig,axes=plt.subplots(1,3,figsize=(12,3.1),facecolor=bg)
    _,images=view(objs,[1,.58,.52],shape=(430,640),span=11.8,render=True)
    for ax,im,title in zip(axes,images,['原模 · 327,680 个三角形','直边 · 54 张蒙皮','曲边 · 54 张蒙皮']):
        ax.imshow(im)
        ax.axis('off')
        ax.set_title(title,fontproperties=font,fontsize=13,color='#1a344b',pad=2)
    fig.subplots_adjust(left=.01,right=.99,bottom=.02,top=.87,wspace=.01)
    fig.savefig(dest/'comparison.png',dpi=150)
