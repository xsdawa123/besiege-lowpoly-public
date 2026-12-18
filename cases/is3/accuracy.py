from stats7 import *
def main(folder):
 q=sub(folder)
 theta,r=np.meshgrid(np.deg2rad(np.arange(0,360,.5)),np.arange(.111,.161,.001))
 o=np.c_[(r*np.cos(theta)).ravel(),(1.796+r*np.sin(theta)).ravel(),np.full(theta.size,2.85)]
 p=cast(engine(q),o,np.tile([0.,0.,-1],(len(o),1)))[:,2]
 z=np.arange(2130,2585,5);ang=np.arange(0,360,2)
 a=polar(m,z,ang);b=polar(q,z,ang)
 return dict(samples=int(np.isfinite(a).sum()),matched=int(np.isfinite(a+b).sum()),miss=int(np.sum(~np.isfinite(b)&np.isfinite(a))),err_mean_mm=float(np.nanmean(abs(a-b))),err_p95_mm=float(np.nanpercentile(abs(a-b),95)),front_samples=p.size,front_missing=int(np.sum(~np.isfinite(p))),front_deep=int(np.sum(p<2.54)),front_z_min=float(np.nanmin(p)))
if __name__=='__main__':
 for folder in sys.argv[1:]:
  print(folder,main(folder))
