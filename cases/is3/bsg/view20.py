from pathlib import Path
import json,sys
d=Path(sys.argv[1]);d.mkdir(exist_ok=True)
s=Path('compare/render.py').read_text('utf-8-sig')
s=s[:s.index('shots=')]+"""def shot(name,axis,lo=(-.64,1.92,.57),hi=(.64,2.28,2.29),margin=.91):
 pts=np.array(np.meshgrid(*zip(lo,hi))).reshape(3,-1).T
 return dict(name=name,**fit(pts,np.array(axis,dtype=float),axes,lens=92,margin=margin))
shots=[shot('front',[.38,.42,1]),shot('plan',[.02,1,.28]),shot('low',[-.73,.17,.85]),shot('side',[1,.35,.21]),shot('turret',[-.85,.24,.58],(-1.3,1.4,-.7),(1.3,2.4,2.38),.99)]
scenes=[(None,None)]*len(cfg['models'])
"""+s[s.index("(root/'cameras.json')"):]
s=s.replace("if False:","if cfg['models'][i]=='src':").replace("a=np.load(root/'scene0.npz')","a=np.load('D:/IS3Lab01/input/mesh.npz')").replace('if k==0 and','if False and').replace("sh.show_cavity=True","sh.show_cavity=False")
(d/'render.py').write_text(s)
(d/'job.json').write_text(json.dumps(dict(models=[str(Path(f).resolve()) if f!='src' else f for f in sys.argv[2:]])))
