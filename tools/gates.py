# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
import json
from pathlib import Path
def checks(ref,new):
 bad=[]
 for name,a in ref.items():
  b=new[name]
  if name.startswith('groove'):
   if b[1]<max(.01,.65*a[1]):bad.append(name+' missing rim')
  else:
   for k,ratio,margin in [('mean',1.15,.004),('p95',1.2,.01),('miss',1,.01),('extra',1,.01)]:
    if b[k]>a[k]*ratio+margin:bad.append(name+' '+k)
 return bad
def gate(folder,base,mode):
 from evaluate import compare
 def read(f):return json.loads(f.read_text())
 bad=compare(read(base/(mode+'.json')),read(folder/'eval'/(mode+'.json')))
 bad+=checks(read(base/'local.json'),read(folder/'eval/local.json'))
 topo=read(folder/'topology.json')
 if topo['shells']!=1 or not topo['water'] or topo['volume']<=0:bad.append('topology')
 if not 1<=topo['count']<150:bad.append('budget')
 if max(q[2] for q in read(folder/'anchors.json'))>.01:bad.append('anchor')
 return bad
