"""Single entry point after independent measurement. No reference inputs."""
import argparse,subprocess,sys,json,os
from pathlib import Path
base=Path(__file__).resolve().parent
def execute(root,original,seed,unity=False):
    if root.exists():raise FileExistsError(root)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUTF8='1',PYTHONHASHSEED='0',MKL_NUM_THREADS='1')
    def run(*args):
        subprocess.run([sys.executable,*map(str,args)],check=True,env=env)
    run(base/'tools/begin.py','iterate',root,'--zip',original,'--records',seed,'--report','run')
    output=root/'run/selected'
    history=json.loads((root/'run/history.json').read_text(encoding='utf8'))
    if history['status']!='sealed':raise RuntimeError('not sealed')
    result={'geometry':history['output'],'unity':'not run','game':'not run'}
    path=root/'status.json'
    def save():path.write_text(json.dumps(result,indent=2),encoding='utf8')
    save()
    if unity:
        result['unity']='pending or failed';save()
        env['PYTHONPATH']=str(base/'tools')
        run('-m','hybridfit.unity',root/'bench',output/'skins.blocks.xml')
        report=json.loads((root/'bench/report.json').read_text())
        if report['counts']['cases']!=history['output']['count']:raise RuntimeError('incomplete Unity run')
        result['unity']='passed';result['max_distance']=report['max_distance'];save()
    print(output/'all.glb')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('source',type=Path)
    ap.add_argument('seed',type=Path)
    ap.add_argument('--unity',action='store_true')
    a=ap.parse_args()
    execute(a.root,a.source,a.seed,a.unity)
