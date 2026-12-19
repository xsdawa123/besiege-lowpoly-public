"""Source-space measurements of the turret fittings and weapons, groups 61-73."""
import numpy as np
from hybridfit.codec import Spec, checked, controls, prism
from hybridfit.primitive import cylinder

F = 2.5


def build():
    output = {}

    def add(name, spec, kind):
        assert name not in output
        checked(spec)
        output[name] = spec, kind

    def pipe(name, a, b, r):
        q,d,m = cylinder(a,b,r)
        add(name,controls(q*F,d*F,m*F),'circle')

    def sweep(name, axis, start, end, xy, arc=None):
        # A true planar mid-surface on the two other axes. For half-annuli
        # all four corner controls are collinear, so supply the transform.
        pts = np.asarray(xy,dtype=float)
        q = np.insert(pts,axis,(start+end)*.5,axis=1)
        if not arc:
            delta = np.eye(3)[axis]*(end-start)
            add(name,prism(q-.5*delta,delta,F),'prism4')
            return
        mid = (pts+np.roll(pts,-1,0))*.5
        for i,p in arc.items():
            mid[i] = p
        m = np.insert(mid,axis,(start+end)*.5,axis=1)
        add(name,Spec(q*F,m*F,pos=q.mean(0)*F,scale=(F*(end-start)/20,)*3,
                      thickness=10.),'coons')

    def oval(name, axis, start, end, x,y, rx,ry):
        phase = np.arange(8)*np.pi/4
        p = np.array([x,y])+np.column_stack([np.cos(phase)*rx,np.sin(phase)*ry])
        sweep(name,axis,start,end,p[::2],dict(enumerate(p[1::2])))

    def ring(name, axis, start,end, x,y, radius,inside):
        # Each half has a separate pair of curved outer and bore edges.
        for s, side in ((1,'a'),(-1,'b')):
            def point(a,b):
                return x+a,y+s*b
            p = [point(t*1.043,-.0014) for t in (radius,-radius,-inside,inside)]
            sweep(name+'_'+side,axis,start,end,p,
                  {0:point(0,radius*1.081),2:point(0,inside*1.085)})

    y = 1.7963
    # 66/1886, 62/1842 and 69/1948. The sight projection on +X is offset.
    sweep('gun_cast',0,-.304,.304,
          [(1.552,2.113),(2.097,2.055),(2.051,2.324),(1.619,2.326)],
          {1:(2.088,2.194),2:(1.816,2.389),3:(1.589,2.224)})
    for s,side in ((1,'upper'),(-1,'lower')):
        # Opposing scallops leave the +X sight opening unobstructed.
        def cheek(x,h):
            return (x,y+s*h,2.329-.244*max(h,0)+(.37-x)*.11)
        p=np.array([cheek(.300,-.056),cheek(.428,-.056),
                    cheek(.426,.150),cheek(.295,.204)])
        m=(p+np.roll(p,-1,0))*.5
        m[0]=cheek(.372,.048)
        m[1]=cheek(.428,.042)
        m[3]=cheek(.296,.060)
        add('gun_sight_'+side,Spec(p*F,m*F,pos=p.mean(0)*F,
                                    scale=(.0072,)*3,thickness=10.),'coons')
    sweep('gun_hood',0,-.383,.383,
          [(2.136,1.799),(2.164,1.799),(2.091,2.246),(2.063,2.246)],
          {1:(2.136,2.024),3:(2.108,2.024)})
    oval('gun_bell',2,2.30,2.468,0,1.82,.263,.218)
    oval('gun_socket',2,2.453,2.589,0,1.809,.193,.177)
    sweep('gun_coax',2,2.279,2.385,[(-.265,1.935),(-.245,1.935),(-.245,1.955),(-.265,1.955)])

    # 67/1923. Smooth taper approximated by fitted successive round sections.
    for index,(z0,z1,r) in enumerate(((2.576,2.948,.123),(2.943,3.829,.101),
                                      (3.824,5.928,.0816))):
        pipe('gun_tube_%d'%index,(0,y,z0),(0,y,z1),r)

    # 67-68/1916. The first and second ports open towards both sides.
    pipe('gun_collar',(0,y,5.92),(0,y,6.112),.115)
    for s, side in ((1,'top'),(-1,'bottom')):
        def lip(x,h):
            return (x,y+s*h)
        sweep('gun_brake_'+side,2,6.101,6.499,
              [lip(.141,.071),lip(-.141,.071),lip(-.095,.071),lip(.095,.071)],
              {0:lip(0,.154),2:lip(0,.114)})
    ring('gun_baffle',2,6.272,6.31,0,y,.149,.064)
    ring('gun_muzzle',2,6.454,6.5399,0,y,.146,.072)

    # 61/1824 and 63/1848 are paired covers. Only +X has a raised round lid.
    for sign,side in ((1,'left'),(-1,'right')):
        sweep('detail_hatch_'+side,1,2.249,2.285 if sign>0 else 2.286,
              [(sign*.001,.097),(sign*.554,.097),(sign*.476,.646),(sign*.001,.646)],
              {1:(sign*.725,.383)})
    pipe('detail_lid',(.436,2.28,.369),(.436,2.328,.369),.238)
    for name,x,z,low,high in [('lid',.436,.479,2.322,2.402),
                               ('hatch',-.499,.239,2.28,2.345),
                               ('roof',.573,.989,2.132,2.265)]:
        pipe('detail_optic_'+name,(x,low,z),(x,high,z),.09)
    pipe('detail_aerial_base',(.8872,2.011,.7814),(.8872,2.169,.7814),.071)
    sweep('detail_aerial',2,.7764,.7864,
          [(.873,2.151),(.901,2.151),(.891,2.934),(.883,2.934)])

    # 61/1696 and 1789. The rear of this open race overhangs the roof.
    ring('detail_race',1,2.331,2.383,-.128,-.231,.311,.265)
    sweep('detail_foot',1,2.235,2.347,[(-.415,-.077),(.179,-.078),(.145,.064),(-.384,.067)])
    sweep('detail_post',0,-.181,-.074,[(2.36,.018),(2.36,.085),(2.651,.214),(2.64,.105)])
    # 70-73. Opposite to the cannon, with a box on the negative X side.
    sweep('detail_receiver',0,-.178,-.077,
          [(2.581,-.281),(2.726,-.281),(2.727,.324),(2.588,.324)],
          {1:(2.766,.004)})
    sweep('detail_ammo',2,-.103,.049,
          [(-.531,2.465),(-.251,2.44),(-.214,2.658),(-.519,2.68)])
    sweep('detail_feed',2,-.101,.046,[(-.261,2.594),(-.165,2.639),(-.15,2.732),(-.245,2.67)])
    sweep('detail_sight',0,-.14,-.066,
          [(2.698,.192),(2.699,.267),(2.916,.281),(2.915,.16)])
    pipe('detail_aa_barrel',(-.1277,2.686,-.274),(-.1277,2.686,-.99),.028)
    pipe('detail_aa_tip',(-.1277,2.686,-.981),(-.1277,2.686,-1.174),.039)
    pipe('detail_gas',(-.1277,2.64,-.103),(-.1277,2.64,-.872),.016)
    return output
