# Besiege LowPoly | Copyright (c) 2026 xsd
"""Single entry point after independent measurement. No reference inputs."""
import argparse,subprocess,sys,json,os
from pathlib import Path
base=Path(__file__).resolve().parent
def execute(root,original,seed,unity=False,budget=150):
    if (root/'run').exists():raise FileExistsError(root/'run')
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONUTF8='1',PYTHONHASHSEED='0',MKL_NUM_THREADS='1')
    def run(*args):
        subprocess.run([sys.executable,*map(str,args)],check=True,env=env)
    if not (root/'structure.lock.json').exists():
        if not (root/'input').exists():
            run(base/'tools/begin.py','start',root,'--source',original)
        raise ValueError('Complete plan, observe, structure, profiles, study, allocation and seal before rerunning on this project')
    run(base/'tools/begin.py','iterate',root,'--source',original,'--records',seed,'--report','run','--budget',budget)
    decision=json.loads((root/'run/selected/quality/result.json').read_text(encoding='utf8'))
    if decision['status']!='checked':raise RuntimeError('Pending quality review')
    output=root/decision['selected']
    history=json.loads((root/'run/history.json').read_text(encoding='utf8'))
    if history['status']!='sealed':raise RuntimeError('not sealed')
    result={'geometry':decision['frozen'],'selected':decision['selected'],'author_geometry':history['output'],'unity':'not run','game':'not run'}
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
    ap.add_argument('--budget',type=int,default=150)
    a=ap.parse_args()
    execute(a.root,a.source,a.seed,a.unity,a.budget)
