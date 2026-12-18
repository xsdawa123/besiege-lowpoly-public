# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
import sys,json,subprocess,hashlib
from pathlib import Path
origin=Path.home()/'Documents/ChatGPT/bsg'
src=origin/'surface_math'
sys.path[:0]=[str(src)]
import verify
from . import surface
def test(files,bench):
 bench=bench.resolve();bench.mkdir(parents=True,exist_ok=False)
 cases=[(f's{j}_{i}',sp) for j,p in enumerate(files) for i,(_,sp) in enumerate(surface.read_bsg(p))]
 verify.Surface=surface.Surface;verify.bench=bench
 (bench/'inputs.txt').write_text(''.join(verify.encode(k,v) for k,v in cases),encoding='ascii')
 script=(src/'probe.ps1').read_text().replace('$root=Split-Path $PSScriptRoot',"$root='"+str(origin)+"'").replace(r"$dir=Join-Path $root 'work\surface_math\bench'","$dir=$PSScriptRoot").replace(r'$PSScriptRoot\probe.cs',str(src/'probe.cs'))
 assert '$dir=$PSScriptRoot' in script
 (bench/'run.ps1').write_text(script,encoding='utf-8-sig')
 subprocess.run(['powershell','-NoProfile','-File',str(bench/'run.ps1')],check=True)
 report=verify.compare(cases)
 report['sources']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
 print(report)
 (bench/'report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':test([Path(x) for x in sys.argv[2:]],Path(sys.argv[1]))
