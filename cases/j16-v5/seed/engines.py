"""Stock skin controls for paired ducts, tail fairing and exhausts. +X is left."""
import numpy as np
from hybridfit.codec import Spec, prism, controls
from hybridfit.primitive import cylinder
S = 2.5

def build():
    data = {}
    def disk(name,a,b,r):
        q,d,m = cylinder(np.asarray(a)*S,np.asarray(b)*S,r*S)
        data[name] = controls(q,d,m), 'circle'
    def quad(name,q,m,h):
        q,m=np.array(q)*S,np.array(m)*S
        data[name]=Spec(q,m,pos=q.mean(0),scale=(h*S*.05,)*3,thickness=10.),'coons'
    def dish(name,x,y,z,r,sag):
        t=np.arange(8)*np.pi/4 + (np.pi/4 if sag>0 else 0)
        q=np.stack([x+r*np.cos(t),y+r*np.sin(t),z+sag*(1+np.arange(8)%2*-0.5)],1)
        quad(name,q[::2],q[1::2],.049)
    def loft(name,a,b,h,v=None):
        # Station loops have four corners interleaved with transverse edge controls.
        a,b=np.array(a),np.array(b)
        if v is None: v=(a[::2]+b[::2])/2
        for i in range(4):
            j=(i+1)%4
            quad(name+str(i),[a[2*i],a[2*j],b[2*j],b[2*i]],
                 [a[2*i+1],v[j],b[2*i+1],v[i]],h)
    def oval(x,y,z,rx,ry,slope=0):
        t=(3+np.arange(8))*np.pi/4
        return np.array([(x+rx*np.cos(a),y+ry*np.sin(a),z+slope*ry*np.sin(a)) for a in t])
    for sign,side in [(1,'L_'),(-1,'R_')]:
        flip=np.array([sign,1.,1.])
        ia,ea,na=[p+side for p in ('intake','engine','nozzle')]
        lip=np.array([(.598,-.345,4.265),(.704,-.937,3.015),(.748,-1.237,2.839),
                      (1.11,-1.198,2.839),(1.479,-1.154,2.839),(1.494,-.864,3.011),
                      (1.354,-.261,4.265),(.960,-.303,4.265)])
        throat=np.array([(.68,-.336,.88),(.735,-.824,.88),(.818,-1.292,.88),
                        (1.188,-1.284,.88),(1.546,-1.221,.88),(1.551,-.773,.88),
                        (1.536,-.235,.88),(1.116,-.291,.88)])
        loft(ia+'lip',lip*flip,throat*flip,.058,np.array([
            (.612,-.356,2.575),(.793,-1.307,1.841),(1.507,-1.221,1.841),(1.445,-.262,2.575)])*flip)
        # Seat the sloping inlet roof against the underside of the center fuselage.
        data[ia+'ramp']=prism(np.array([(.607,-.398,2.84),(1.404,-.305,2.84),
                                      (1.61,-.281,.35),(.687,-.389,.35)])*flip,[0,.202,0],S),'prism4'
        neck=np.array([(.775,-.153,-2.4),(.674,-.625,-2.4),(.855,-1.005,-2.4),
                        (1.222,-1.171,-2.4),(1.619,-1.012,-2.4),(1.777,-.588,-2.4),
                        (1.646,-.143,-2.4),(1.22,.128,-2.4)])
        loft(ia+'duct',throat*flip,neck*flip,.116,np.array([
            (.731,-.27,-.76),( .858,-1.112,-.76),(1.602,-1.105,-.76),(1.643,-.161,-.76)])*flip)
        dish(ia+'fan',1.212*sign,-.636,-1.787 if sign>0 else -1.766,.529,-.224)
        # Match the first and last sampled facets, including the thickness
        # offset. The axial stations overlap the duct and rim just inside.
        def shell(key,a,b):
            for i in range(4):
                angles=np.radians(135+90*i+np.array([.29,45.,89.71]))
                def ring(x,y,z,r):
                    radius=r*np.array([1.,1.131,1.])
                    return np.stack([x+radius*np.cos(angles),y+radius*np.sin(angles),np.full(3,z)],1)*flip
                A,C=ring(*a),ring(*b)
                B=(A+C)/2
                quad(key+str(i),[A[0],A[2],C[2],C[0]],[A[1],B[2],C[1],B[0]],.116)
        shell(ea+'casing',(1.214,-.533,-2.367,.555),(1.206,-.512,-5.909,.503))
        # Tapered fixed root below the two fins. The moving surfaces stay separate.
        data[ea+'root']=prism(np.array([(1.714,.012,-2.35),(1.714,-.622,-2.35),
                          (1.714,-.69,-5.545),(1.714,-.51,-5.545)])*flip,[.511*sign,0,0],S),'prism4'
        shell(na+'ring',(1.206,-.512,-5.883,.503),(1.205,-.528,-6.637,.47))
        dish(na+'turbine',1.205*sign,-.535,-4.866,.552,.864)
        # The raised nacelle springs from under the flat wing deck.
        # Fit both crowns along their full length including the buried tips.
        quad(ea+'fairing',np.array([(.613,-.519,-1.23),(1.94441,-.463,-1.23),
                                   (1.66761,-.55468,-5.921),(.691,-.50,-5.921)])*flip,
             np.array([(1.27081,.012,-1.23),(1.76393,-.38625,-3.68),
                       (1.26289,.02243,-5.921),(.602,-.40,-3.68)])*flip,.163)
        data[ea+'fairing'][0].scale=np.array([.34591,.20205,.16])*.125
        quad('tailbody_'+side+'web',np.array([(.125,-.104,-2.41),(.976,-.104,-2.41),
                                              (.323,-.25,-8.258),(.119,-.25,-8.258)])*flip,
             np.array([(.51,-.104,-2.41),(.84,-.201,-4.40),(.221,-.25,-8.258),
                       (.122,-.201,-4.40)])*flip,.26)
    root=oval(0,-.081,-2.36,.313,.251)
    tip=oval(0,-.273,-8.273,.173,.18)
    body=oval(0,-.216,-5.97,.269,.29)
    loft('tailbody_spine',root,tip,.102,body[::2])
    disk('tailbody_chute',(0,-.299,-8.752),(0,-.266,-8.206),.145)
    return data
