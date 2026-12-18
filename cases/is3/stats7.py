from section7 import *
def sub(d,keys=['root']):
 s=tr.load(Path(d)/'all.glb',force='scene');names=[n for r in read(Path(d)/'plan.json') if r['name'].split()[0] in keys for n in r['units']]
 return tr.util.concatenate([s.geometry[n] for n in names])
if __name__=='__main__':
 z=np.arange(2130,2585,5);ang=np.arange(0,360,2)
 ref=polar(m,z,ang)
 for d in ['trial6/model',sys.argv[1]]:
  u=sub(d);q=polar(u,z,ang);e=q-ref
  print(d,'miss',np.sum(~np.isfinite(q)&np.isfinite(ref)),'mean,p95',np.nanmean(abs(e)),np.nanpercentile(abs(e),95))
  for j in range(6,len(z),10):print(z[j],np.round(q[j,::15]).astype(int))
  print(u.bounds)
