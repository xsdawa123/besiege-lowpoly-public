from stats7 import *
from hybridfit.codec import Spec,sample
theta,r=np.meshgrid(np.deg2rad(np.arange(0,360,.5)),np.arange(.111,.161,.001))
o=np.c_[(r*np.cos(theta)).ravel(),(1.796+r*np.sin(theta)).ravel(),np.full(theta.size,2.85)]
dirs=np.tile([0.,0.,-1],(len(o),1))
def co(k,p,m,h):
 p=p*.0025
 ms.append(sample(Spec(p,m*.0025,pos=p[0],scale=sc,thickness=10.),2.5))
for a,b in [(36,36),(36,34),(37,34),(38,35),(39,36),(39,35),(40,36),(38,32)]:
 ms=[]
 sc=np.array([a,a,b])*.00025
 s=Path('loft16.py').read_text().split('# +X')[0].replace('scale=[.009]*3','scale=sc')
 exec(s)
 q=tr.util.concatenate(ms)
 p=cast(engine(q),o,dirs)[:,2]
 print(a,b,np.isnan(p).sum(),(p<2.54).sum(),np.nanmin(p))
