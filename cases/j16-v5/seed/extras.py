"""Visual groups, measured in original OBJ space. Stowed landing gear."""
import numpy as np
from hybridfit.codec import controls,prism
from hybridfit.primitive import cylinder

def build():
    out={}
    def tube(k,a,b,r):
        q,d,m=cylinder(np.array(a)*2.5,np.array(b)*2.5,r*2.5)
        out[k]=controls(q,d,m),'circle'
    def slab(k,q,d):
        out[k]=prism(q,d,2.5),'prism4'
    for s,side in [(1,'L'),(-1,'R')]:
        def across(name,x0,x1,yz):
            slab(name+side+'_0',[[x0*s,y,z] for y,z in yz],[(x1-x0)*s,0,0])
        tube('wheel'+side+'_main',[1.467*s,-.12,1.331],[1.481*s,.221,1.343],.512)
        slab('gear'+side+'_door',[[s*x,y,z] for x,y,z in [(1.62,-.516,.44),(2.401,-.105,.805),(2.201,-.166,1.59),(1.62,-.516,1.962)]],[0,.106,0])
        slab('gear'+side+'_cover',[[s*x,y,z] for x,y,z in [(1.846,-.696,-1.76),(2.078,-.33,-1.65),(2.011,-.102,.64),(1.797,-.497,.53)]],[-.102*s,.097,0])
        across('tip',7.219,7.384,[(.055,-4.119),(-.017,-.472),(-.261,-.777),(-.132,-3.61)])
        across('rail',3.49,3.615,[(-.021,-1.291),(-.026,.69),(-.639,1.276),(-.569,-1.71)])
        for key,x,y,z,t,end,r,b in [('inner',3.552,-.634,-1.73,-.737,2.195,.102,.252),('outer',7.311,-.269,-3.251,-.348,-.223,.088,.187)]:
            tube(key+side+'_load',[s*x,y,z],[s*x,t,end],r)
            slab(key+side+'_fin',[[s*(x+u),y+u-.014,z+v] for u,v in [(-b,.02),(b,.02),(b*.48,.49),(-b*.48,.49)]],[0,.027,0])
    tube('wheelC_front',[-.233,-.121,7.135],[.233,-.121,7.135],.302)
    tube('gearC_leg',[0,-.108,5.326],[0,-.107,6.948],.109)
    return out
