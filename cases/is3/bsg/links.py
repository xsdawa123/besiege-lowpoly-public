from export17 import *
from collections import defaultdict
r=load(sys.argv[1]+'.geometry.json')
b={int(k):a['id'] for k,a in r['blocks'].items()}
ix={j:i for i,j in enumerate(k for k in b if b[k]==73)}
pairs=defaultdict(list);sh=r['shapes']
for i,j,k,l,x in r['source_to_target']:pairs[i].append((j,k,l,x))
print(Counter((b[i],b[j]) for i,j,k,l,x in r['source_to_target']))
for i,aa in pairs.items():
 if b[i]==73:
  ts=[(ix.get(j,'B'+str(j)),round(x,5)) for j,k,l,x in aa if j<i or b[j]!=73]
  if ts:print(ix[i],labels[ix[i]]['zone'],ts[:12])
 elif b[i]==7:print('brace',i,'missing',set(b)-{j for j,*_ in aa}-{i})
 else: print(i,'to',[(ix.get(j,'B'+str(j)),round(x,4)) for j,k,l,x in aa][:12])
print('missing',set(ix)-{j for j,*_ in pairs[max(b)]})
