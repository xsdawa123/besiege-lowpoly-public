from pathlib import Path
import sys,json
d=Path(sys.argv[1])
s=Path('compare/render.py').read_text('utf-8-sig')
s=s[:s.index('shots=')] + """def shot(name,amin,amax,dir):
 pts=np.array(np.meshgrid(*zip(amin,amax))).reshape(3,-1).T
 return dict(name=name,**fit(pts,np.array(dir,dtype=float),axes,lens=77,margin=.93))
shots=[shot('cheek',[-1.4,1.49,-.63],[1.4,2.4,2.32],[-1,.23,.52]),shot('nose',[.68,1.,1.42],[1.62,1.55,2.76],[.86,.43,1]),shot('over',[.62,1.,1.48],[1.61,1.55,2.73],[.65,1.6,.75]),shot('front',[-1.35,1.,1.45],[1.63,2.31,2.66],[.5,.19,1]),shot('aft',[0,1.45,-.7],[1.41,2.28,1.72],[1,.4,-.46]),shot('fender',[-1.64,1.,1.29],[-.7,1.52,2.83],[-1,.13,.41]),big[0]]
scenes=[(None,None)]*len(cfg['models'])
""" + s[s.index("(root/'cameras.json')"):]
s=s.replace('if False:',"if cfg['models'][i]=='src':").replace("a=np.load(root/'scene0.npz')","a=np.load('D:/IS3Lab01/input/mesh.npz')").replace(" for k,a in enumerate(shots):",""" for ob in s.objects:
  if ob.type=='MESH':
   if ob.name.startswith('part_') and 101<=int(ob.name[5:8])<=118:
    import bmesh
    bm=bmesh.new();bm.from_mesh(ob.data)
    for f in bm.faces:f.smooth=True
    for e in bm.edges:
     if e.calc_face_angle(0)>.81:e.smooth=False
    bm.to_mesh(ob.data);bm.free()
 for k,a in enumerate(shots):""")
s=s.replace('if k==0 and','if False and')
(d/'render.py').write_text(s)
(d/'job.json').write_text(json.dumps(dict(models=['src',str(Path('IS-3_150/back.glb').resolve()),str((d/'back.glb').resolve())] if len(sys.argv)>2 else [str((d/'back.glb').resolve())])))
