"""Replay the panel parameters in the isolated Unity scene without changing the previous run."""
from experiment import *
import verify,subprocess,hashlib

dest=HERE/'results'
sample=dest/'CurvedShell_54.bsg'
cases=[('shell'+str(i),s) for i,(_,s) in enumerate(read_bsg(sample))]
for kind in ['straight','curved']:
    for i,s in enumerate(json.loads((dest/(kind+'.json')).read_text())):
        cases.append((kind+str(i),Spec(**s)))
assert len(cases)==62
bench=HERE.parent/'work/surface_math/fit_bench'
bench.mkdir(parents=True,exist_ok=True)
verify.bench=bench
(bench/'inputs.txt').write_text(''.join(verify.encode(k,v) for k,v in cases),encoding='ascii')
source=HERE.parent/'surface_math'
script=(source/'probe.ps1').read_text().replace(
    '$root=Split-Path $PSScriptRoot',"$root='"+str(HERE.parent)+"'").replace(
    r'work\surface_math\bench',r'work\surface_math\fit_bench').replace(
    r'$PSScriptRoot\probe.cs',str(source/'probe.cs'))
(bench/'run.ps1').write_text(script,encoding='utf-8-sig')
subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(bench/'run.ps1')],check=True)
r=verify.compare(cases)
r['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
             [sample,bench/'Bench_Data/Managed/Assembly-CSharp.dll',bench/'inputs.txt',bench/'results.txt']}
(dest/'unity.json').write_text(json.dumps(r,indent=2))
print(r)
