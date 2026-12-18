from pathlib import Path as P
import os,sys,datetime,subprocess,json,hashlib,concurrent.futures as cf
os.chdir(P(__file__).resolve().parent)
from logbook import log
from evaluate import compare,B
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def call(*args):
 r=subprocess.run(list(map(str,args)),capture_output=True)
 with (d/'commands.log').open('ab') as f:f.write(str(args).encode()+b'\n'+r.stdout+r.stderr)
 if r.returncode:raise RuntimeError(str(args)+str(r.stderr[-550:]))
def py(*args):call(sys.executable,*args)
def stage(k,fn,files):
 stamp=d/(k+'.done')
 def state():return {str(p):sha(p) for p in files}
 if stamp.exists() and all(p.is_file() for p in files) and read(stamp)==state():return
 log(d.name+' '+k+' 开始');fn()
 stamp.write_text(json.dumps(state()));log(d.name+' '+k+' 完成')
def assess(pair):
 label,mode=pair;dest=d/label/mode
 src={'baseline':P('reference/all.glb'),'candidate':d/'h/all.glb','negative':P('negative.glb')}[label]
 stage(label+'_'+mode,lambda:py('evaluate.py',d/'input/mesh.npz',src,dest,mode,'regions.json'),[dest/(mode+'.json')])
def run(z,t):
 manifest={str(p):sha(p) for p in [z,t,*P().glob('*.py'),*P().glob('*.json')]}
 f=d/'manifest.json'
 if f.exists() and manifest!=read(f):raise ValueError('New run required')
 f.write_text(json.dumps(manifest))
 for src,key,k,label in [(z,'hstv','input','h'),(t,'type_frame','tin','t')]:
  a=d/k;b=d/label
  stage(k,lambda:py('ingest.py',src,a),[a/'mesh.npz',a/'input.json'])
  stage(label,lambda:py('build.py',a,b,key),[b/p for p in ['all.glb','units.json','seal.json','topology.json','joined.glb']])
  meta=read(b/'seal.json');assert meta['sha']==sha(b/'all.glb')
  log(d.name+' '+label+' 封存 '+meta['sha'])
  q=read(b/'topology.json')
  assert q['water'] and q['shells']==1 and q['volume']>0 and 0<q['count']<150
  stage(label+'tests',lambda:py('variants.py',a,b,key,d/(label+'tests')),[d/(label+'tests/tests.json')])
 assert sha(d/'t/all.glb')=='017f442f5146a23e34f8c6e843df4bac50d3e88ba3715a2695684d77b5091441'
 assert sha(P('reference/all.glb'))=='a5ed681157f412d7edbc7c9af9540fd16d7d8552eabb9c99c738f4002b39d40d'
 modes=['dev','audit','final','reserved']
 with cf.ThreadPoolExecutor(2) as pool:list(pool.map(assess,[(l,m) for m in modes for l in ['baseline','candidate']]+[('negative','dev')]))
 def metric(l,m):return read(d/l/m/(m+'.json'))
 results={m:compare(metric('baseline',m),metric('candidate',m)) for m in modes}
 neg=compare(metric('baseline','dev'),metric('negative','dev'))
 out={'issues':results,'negative':neg,'identical':sha(d/'h/all.glb')==sha(P('reference/all.glb'))}
 (d/'report.json').write_text(json.dumps(out,indent=2))
 print(out)
 assert not any(results.values()) and neg and len(metric('candidate','reserved')['views'])==8
 for label,file in [('input','raw'),('h',d/'h/all.glb')]:
  stage('render'+label,lambda:call(B,'-b','--factory-startup','--python-exit-code','2','-P','render.py','--',file,d/label),[d/label/('cam%d.png'%i) for i in range(6)]+([d/label/'candidate.blend'] if label=='h' else []))
 log(d.name+' 完成，详见 report.json')
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--resume');p.add_argument('--h',default='E:/动画关键帧/人物素材测试/HSTV-L.zip');p.add_argument('--t',default='E:/动画关键帧/人物素材测试/10_式_战_车.zip');args=p.parse_args()
 d=P('work')/(args.resume or 'run'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
 assert d.name.startswith('run') and d.resolve().parent==P('work').resolve()
 d.mkdir(parents=True,exist_ok=bool(args.resume))
 try:run(P(args.h),P(args.t))
 except Exception as e:log(str(e)+' 续跑 python run.py --resume '+d.name);raise
