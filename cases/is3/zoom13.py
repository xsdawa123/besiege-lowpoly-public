from mesh import *
import subprocess
from PIL import Image,ImageDraw,ImageFont
folder=Path(sys.argv[1]).resolve();d=folder/'zoom';d.mkdir(exist_ok=True)
p=Path('D:/LPBench/tools/adaptive_render.py').read_text(encoding='utf-8-sig')
p=p[:p.index('data=np.load')]+"""
pts=np.array(np.meshgrid([-.094,.646],[1.50,2.13],[2.132,2.57])).reshape(3,-1).T
axes=np.eye(3);scale=2.3;warn=[]
shots=[dict(name=str(i),**fit(pts,np.array(k,dtype=float),axes,lens=64,margin=.91)) for i,k in enumerate([[.78,.2,1],[.24,-.08,1],[1,.08,.21],[.77,-.4,1],[.72,.83,.61],[-.74,.47,1]])]
shots.append(dict(name='whole',**json.loads(Path('D:/IS3Lab01/trial6/views/views/cameras.json').read_text(encoding='utf8'))['shots'][0]) if False else json.loads(Path('D:/IS3Lab01/trial6/views/views/cameras.json').read_text(encoding='utf8'))['shots'][0])
scenes=[(None,None)]*3
"""+p[p.index("(root/'cameras.json')"):]
p=p.replace('str(Path(__file__).parent)',repr('D:/LPBench/tools')).replace("  me=b.data.meshes.new('source')","  a=np.load(root/'scene0.npz');v=a['v'];f=a['f']\n  me=b.data.meshes.new('source')").replace('  for ob in list(s.objects):','  for ob in list(s.objects):')
(d/'render.py').write_text(p,encoding='utf8')
np.savez(d/'scene0.npz',v=v,f=f)
save(d/'job.json',dict(models=['source',str(Path('fit12/model/all.glb').resolve()),str(folder/'all.glb')]))
with (d/'render.log').open('wb') as out: subprocess.run(['D:/steam/steam1/steamapps/common/Blender/blender.exe','-b','--factory-startup','--python-exit-code','1','-P',str(d/'render.py'),'--',str(d)],stdout=out,stderr=subprocess.STDOUT,check=True)
for w in [450,940]:
 h=int(w*.6);pic=Image.new('RGB',(3*w+8,51+6*(h+4)),'#182932');ctx=ImageDraw.Draw(pic)
 for j,title in enumerate(['原始网格','上版曲面炮盾','补回单侧挡板']):
  ctx.text((j*(w+4)+18,8),title,font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',23),fill='white')
  for i in range(6):pic.paste(Image.open(d/str(j)/(str(i)+'.png')).resize((w,h),Image.Resampling.LANCZOS),(j*(w+4),51+i*(h+4)))
 pic.save(folder/('zoom%d.png'%w))
