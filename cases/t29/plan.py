# Besiege LowPoly | xsd | T29 exterior case
import numpy as np, hashlib
from pathlib import Path
d=np.load('input/mesh.npz')
if hashlib.sha256(b''.join(d[k].tobytes() for k in ('v','f','offsets'))).hexdigest() != 'ff096a77f44240da19a8f5e71e6fe216760c87b8e2f18b8fa832b3efb5573cd7':
 raise ValueError('Different mesh or ordering. Do not reuse this case.')
if any(Path(name+'.json').exists() for name in ('plan','interfaces','layers','frame','regions','focus')):
 raise FileExistsError('Use a new work directory.')
import numpy as np,json,trimesh as tr
from pathlib import Path
data=np.load('input/mesh.npz');v,f,o=[data[x] for x in ['v','f','offsets']]
a=np.load('inventory/faces.npz');g=a['group'];i=a['island'];p=a['patch'];t=v[f]

from parts import write
from collections import defaultdict
rows=[];layers=defaultdict(list);used=np.zeros(len(t),bool)
def reg(name,ids=None,mask=None):
 q=(np.isin(g,ids) if mask is None else mask)&~used
 if not q.any():raise RuntimeError(name)
 layers[layer].append(len(rows));used[q]=True
 sel={'face':np.flatnonzero(q).tolist()} if mask is not None else {'group':ids}
 rows.append(dict(name=name,select=sel,**({'role':'track'} if name.startswith('track') else {})))
x,y,z=t.mean(1).T
layer='hull'
reg('nose',mask=(g<=2)&(z>=2.62)&(abs(x)<1.14))
reg('back',mask=(g<=2)&(z<-3.08)&(abs(x)<1.12))
for u,sign in [('L',1),('R',-1)]:
 reg('shelf'+u,mask=(g<=2)&(sign*x>=1.12))
reg('deck',mask=(g<=2)&(y>1.425))
reg('tub',mask=(g<=2)&(np.isin(i,[0,326,1168])|(abs(x)>.97)|(y<.56)))
reg('inside',mask=g<=2)
for u,groups in [('L',[31,32,33]),('R',[30,35,34])]:
 for a,b in zip(['wing','skirt','mud'],groups):reg(a+u,[b])
reg('pioneer',[23,24,25,26,27,28,29]);reg('rack',[22,115])
reg('engine',[36,37,38,39,50,51]);reg('driver',[40,41])
reg('lights',[42,43,44,45,46,47]);reg('links',[48,49]);reg('bowMG',[122,123])
layer='chassis'
for u,ids in [('L',([3],[4,21],[83,57,60,56,54,87,92,95],[8,9,10,11,12,13,14])),('R',([6],[5,52],[106,98,101,89,91,105,109,112],[7,15,16,17,18,19,20]))]:
 for k,h in zip(['track','ends','road','return'],ids):reg(k+u,h)
reg('armsL',mask=~np.isin(g,list(range(63,83))+[128,139])&(x>=0));reg('armsR',mask=~np.isin(g,list(range(63,83))+[128,139]))
layer='turret'
reg('ring',mask=(g==63)&(y<1.695))
reg('cupola',mask=((g==63)&(y>2.925)&(abs(x)<.47)&(z<0))|np.isin(g,[65,71]))
reg('post',mask=(g==63)&(y>2.908)&(z>.4)&(x>.4))
reg('roof',mask=(g==63)&(y>2.728))
reg('tail',mask=(g==63)&(z<-.25))
reg('cheekL',mask=(g==63)&(x>=0));reg('cheekR',mask=g==63)
reg('hatch',[66]);reg('handles',[67,68]);reg('ports',[69,70]);reg('packs',[72]);reg('aagun',list(range(78,83)));reg('aerial',[128,139])
layer='gun'
reg('mask',[73]);reg('breech',[64]);reg('barrel',mask=(g==74)&(i==3276));reg('brake',mask=np.isin(g,[74,75]));reg('twins',[76,77])
assert used.all()
write(Path('plan.json'),rows);write(Path('layers.json'),layers)
write(Path('frame.json'),dict(up=[0,1,0],front=[0,0,1]))
for j,r in enumerate(rows):print(j,r['name'],end=' ')
regions={'bow':[[-1.92,.4,2.25],[1.92,1.9,3.96]],'mask':[[-1.05,1.65,1.8],[1.05,2.82,2.84]],'bustle':[[-1.29,1.68,-1.94],[1.29,3.25,.2]],'muzzle':[[-.29,1.91,7.12],[.29,2.43,7.87]],'top':[[-1.1,2.7,-1.63],[1.1,3.56,1.99]],'running':[[-1.92,-.05,-3.51],[1.92,1.35,3.94]]}
for name in ['regions','focus']:write(Path(name+'.json'),regions)


from parts import read,write
from pathlib import Path
plan=read(Path('plan.json'))
a=[]
def window(name,keys,corner,dims,side='front',tol=85,span=110,step=10):
 col,row={'front':([1,0,0],[0,-1,0]),'top':([1,0,0],[0,0,1]),'side':([0,0,1],[0,-1,0]),'low':([1,0,0],[0,0,-1])}[side]
 a.append(dict(name=name,parts=keys,origin=[x*.001 for x in corner],col=col,row=row,size=[int(x/step) for x in dims],step=step*.001,tolerance=tol*.001,min_span=span*.001))
window('nose-break',[0,5,4],[-850,1360,3800],[1700,600],tol=54,span=55)
window('nose-deck',[0,4,5],[-470,2000,2410],[940,1100],'top',55,75)
for u,xx,b in [('L',1210,7),('R',-1770,10)]:
 window('wing-'+u,[b,b+1,2+(u=='R')],[xx,1800,2150],[550,1280],'top',72,90)
 window('side-'+u,[b,b+1,2+(u=='R')],[xx,1800,-1100],[550,2800],'top',60,90)
window('sight',[43,44],[-574,2450,3000],[240,222],tol=47,span=49,step=2)
window('mantlet-barrel',[43,44,45],[-195,3100,2190],[390,890],'top',tol=76,span=90,step=5)
window('forehead',[33,35,36,43,44],[-330,3300,540],[660,1370],'top',68,100)
window('stern-floor',[34,35,36],[-430,1200,-480],[860,1000],'low',75,90)
window('turret-side',[34,35,36,33], [2000,2600,-1290],[2550,320],'side',80,100)
window('stern-roof',[33,34,35,36,31,39],[-250,3400,-1410],[500,1590],'top',100,130)
write(Path('interfaces.json'),a)
