from mesh import *
from autoview import frame
import subprocess
from PIL import Image
axes,w=frame(t)
for n,ii in [('top',(g>=61)&(g<=73)),('body',(g<61)|(g>73))]:
 d=Path(n);d.mkdir(exist_ok=True)
 vv,ff=np.unique(f[ii].flatten(),return_inverse=True)
 file=d/'scene0.npz';np.savez(file,v=v[vv],f=ff.reshape(-1,3))
 save(d/'job.json',dict(src=str(file.resolve()),models=['raw'],seed='base57',regions=[],frame=dict(up=axes[1].tolist(),front=axes[2].tolist())))
 subprocess.run(['D:/steam/steam1/steamapps/common/Blender/blender.exe','-b','--factory-startup','--python-exit-code','1','-P','D:/LPBench/tools/adaptive_render.py','--',str(d.resolve())],stdout=subprocess.DEVNULL,check=True)
 p=Image.new('RGB',(1400,1260))
 for j,k in enumerate([0,1,3,4,5,7]):p.paste(Image.open(f'{n}/0/{k}.png').resize((700,420)),(j%2*700,j//2*420))
 p.save(n+'.png')
