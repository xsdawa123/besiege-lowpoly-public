from pathlib import Path
import numpy as np,sys,json,tempfile,subprocess
import trimesh as tr
from parts import scan,read,write,partition
from argparse import Namespace
def run(*argv,expected=0):
 c=subprocess.run([sys.executable,str(Path(__file__).with_name('parts.py')),*map(str,argv)],capture_output=True)
 if c.returncode!=expected:raise RuntimeError((c.stdout+c.stderr)[-700:])
def main():
 with tempfile.TemporaryDirectory(dir='.') as temp:
  d=Path(temp);src=d/'mesh.npz';out=d/'inv';plan=d/'plan.json';r=d/'report'
  exterior=tr.creation.box([3,4,5]);inner=tr.creation.box([.01,.02,.03]);side=tr.creation.icosphere(subdivisions=1,radius=.14);side.apply_translation([2.5,0,0])
  m=tr.util.concatenate([exterior,inner,side]);np.savez(src,v=m.vertices,f=m.faces)
  scan(Namespace(src=src,out=out,blind=False,angle=35))
  info=read(out/'inventory.json');assert info['groups']==1 and info['islands']==3 and info['patches']>=13
  rows=[dict(name=n,select={'island':[i]}) for i,n in enumerate(['shell','inside','side'])]
  for bad in [rows[:2],rows+[dict(name='twice',select={'island':[0]})]]:
   write(plan,bad)
   try:partition(out,plan)
   except ValueError as e:print('Rejected',e)
   else:raise AssertionError('missed error')
  write(plan,rows)
  model=d/'candidate.glb';tr.Scene({'shell':exterior,'side':side}).export(str(model))
  args=[src,out,'--plan',plan,'--report',r,'--pixels','112']
  run('measure',*args,'--model',model,expected=1)
  rows[0]['units']=['shell'];rows[2]['units']=['side'];write(plan,rows)
  run('measure',*args,'--model',model)
  q=read(r/'measure.json')
  assert q[1]['units']==[] and all(x['src']>0 and x['dst']==0 for x in q[1]['views'])
  run('check',*args,'--model',model,expected=2)
  test=read(r/'review.json')
  for i,x in enumerate(test['parts']):
   x.update(status=['kept','omitted','kept'][i],observation='test shape '+x['name'],dimensions=str(q[i]['bounds']),interfaces='no contact',tradeoff='test omission' if i==1 else 'identical')
  write(r/'review.json',test)
  run('check',*args,'--model',model)
  model.write_bytes(model.read_bytes()+b'changed')
  run('check',*args,'--model',model,expected=1)
  print('PASS: hidden part, duplicate, missing, unassigned unit, pending, recorded omission, stale file')
if __name__=='__main__':main()
