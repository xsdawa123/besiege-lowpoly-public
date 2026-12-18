# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from pathlib import Path
import os,sys,hashlib,json,subprocess,shutil,datetime,traceback,argparse
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0,str(ROOT/'tools'))
from logbook import log
from evaluate import B
from gates import gate
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(*args):
 print('RUN',*args,flush=True)
 result=subprocess.run(list(map(str,args)),capture_output=True)
 with (d/'run.log').open('ab') as out:
  out.write(('\n'+str(args)+'\n').encode());out.write(result.stdout+result.stderr)
 if result.returncode:raise RuntimeError((result.stdout+result.stderr)[-1300:].decode('utf8','replace'))
def py(script,*args):run(sys.executable,Path('tools')/(script+'.py'),*args)
def render(file,folder):run(B,'-b','--factory-startup','--python-exit-code','2','-P','tools/render.py','--',file,folder)
def mark(name):
 (d/'stage.txt').write_text(name,encoding='utf8')
 log(f'{d.name}　{name}')
def reorder(inp):
 import numpy as np
 order=json.loads(Path('cases/group_order.json').read_text())
 desc=json.loads((inp/'input.json').read_text())
 if desc['groups']==order:return
 if set(desc['groups'])!=set(order):raise ValueError('Unmapped groups; prepare new AI plan')
 with np.load(inp/'mesh.npz') as a:
  v,f,o=a['v'],a['f'],a['offsets']
 by={key:f[o[i]:o[i+1]] for i,key in enumerate(desc['groups'])}
 np.savez(inp/'mesh.npz',v=v,f=np.vstack([by[key] for key in order]),offsets=np.cumsum([0]+[len(by[key]) for key in order]))
 desc['groups']=order;(inp/'input.json').write_text(json.dumps(desc))
def main():
 inp=d/'input';bench=d/'benchmark'
 inp.mkdir(exist_ok=True);bench.mkdir(exist_ok=True)
 expected={'archive':sha(args.zip),'tools':{str(p):sha(p) for p in [*Path('tools').glob('*.py'),*Path('cases').glob('*.*'),Path('records/regions.json'),Path('run.py')] if p.is_file()}}
 state=d/'manifest.json'
 if state.exists() and json.loads(state.read_text())!=expected:raise RuntimeError('Input or tool changed. Start a new run.')
 state.write_text(json.dumps(expected,indent=2))
 def stage(name,files,callback):
  check=d/(name+'.json')
  if check.exists() and all(p.exists() for p in files) and json.loads(check.read_text())=={str(p):sha(p) for p in files}:
   mark(name+' 校验一致，复用');return
  mark(name+' 开始')
  callback()
  check.write_text(json.dumps({str(p):sha(p) for p in files},indent=2))
  mark(name+' 完成')
 def read():py('ingest',args.zip,inp);reorder(inp)
 stage('01_input',[inp/'mesh.npz',inp/'input.json'],read)
 stage('02_build',[d/k for k in ['all.glb','upper.glb','lower.glb','joined.glb','topology.json','anchors.json','units.json']],lambda:py('buildcase',inp,d))
 model=d/'all.glb'
 sealed=sha(model)
 mark('03 封存候选 SHA256 '+sealed)
 ref=Path('reference/Low.glb')
 if sha(ref)!='f2efc137e7084700a99792bab940543ed0d3309661a06ab166eba5251af7645e':raise RuntimeError('Check reference')
 split=sum(x['layer']=='lower' for x in json.loads((d/'units.json').read_text()))
 for tag,file,n,folder in [('std',ref,59,bench),('gen',model,split,d/'eval')]:
  stage('04_local_'+tag,[folder/'local.json'],lambda:py('local',inp/'mesh.npz',file,n,folder))
  for mode in ['dev','audit','final']:
   stage('05_'+tag+'_'+mode,[folder/(mode+'.json')],lambda:py('evaluate',inp/'mesh.npz',file,folder,mode,'records/regions.json'))
 for tag,file,dest in [('src','raw',inp),('ref',ref,bench),('gen',model,d)]:
  images=[dest/f'cam{i}.png' for i in range(10)]
  if tag=='gen':images+=[d/'candidate.blend']
  stage('06_images_'+tag,images,lambda:render(file,dest))
 py('sheet',d,inp,bench)
 assert sha(model)==sealed
 bad={mode:gate(d,bench,mode) for mode in ['dev','audit','final']}
 (d/'issues.json').write_text(json.dumps(bad,indent=2))
 if set(bad)!=set(['dev','audit','final']):raise ValueError('Incomplete benchmark')
 print(bad)
 if any(bad.values()):mark('07 自动检查不通过，查看 issues.json，保留候选');return 2
 mark('07 自动检查通过。仍需查看 front.png、overview.png 的接缝与开口。')
 return 0
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--zip',default='E:/动画关键帧/人物素材测试/10_式_战_车.zip');ap.add_argument('--resume');args=ap.parse_args()
 d=Path('work')/(args.resume or datetime.datetime.now().strftime('run_%Y%m%d_%H%M%S_%f'))
 if d.resolve().parent!=(ROOT/'work').resolve() or not d.name.startswith('run_'):raise ValueError(d)
 d.mkdir(parents=True,exist_ok=bool(args.resume))
 try:sys.exit(main())
 except Exception as e:
  mark('中断 '+str(e)[:550]+' 复查 run.log，恢复命令 python run.py --resume '+d.name);raise
