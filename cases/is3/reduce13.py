from sec import *
s=tr.load('fit12/model/all.glb',force='scene')
parts=[s.geometry['part_%03d'%i] for i in range(104)]
for rem in [[65,81],[66,82],[58],[58,65,81],[65,81,66,82]]:
 ms=[p for i,p in enumerate(parts) if i not in rem]
 v=tr.boolean.union(ms)
 d=tr.boolean.difference([tr.boolean.union([parts[i] for i in rem]),v])
 print(rem,round(d.volume*1e6),len(v.split(only_watertight=False)),[(round(x.volume*1e6),fmt(x.bounds,1000)) for x in sorted(d.split(only_watertight=False),key=lambda x:-x.volume)[:3]])
