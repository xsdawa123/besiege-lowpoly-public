"""Exterior in source coordinates, Y up and Z forward."""
import numpy as np
from hybridfit.codec import prism, controls, checked
from hybridfit.primitive import cylinder

F = 2.5


def build():
    records = {}

    def add(name, spec, kind):
        checked(spec)
        key = 'hull_' + name
        assert key not in records
        records[key] = spec, kind

    def slab(name, points, delta, side=1):
        if len(points)==3:
            a,b,c=np.asarray(points)
            points=[a,b,c+.006*(b-c),c+.006*(a-c)]
        signs = np.array([side, 1, 1])
        add(name, prism(points * signs, delta * signs, F), 'prism%d' % len(points))

    def transverse(name, yz, w, x=0):
        slab(name, [(x-w,y,z) for y,z in yz], [2*w,0,0])

    def tube(name, a, b, r):
        q,d,m = cylinder(np.array(a)*F, np.array(b)*F, r*F)
        add(name, controls(q,d,m), 'circle')

    def arch(name, side, inner, outer, start, middle, end, gauge):
        # Same sampled spline on both faces of a bent mudguard.
        q = np.array([[side*x, *k] for x,k in [(inner,start),(outer,start),(outer,end),(inner,end)]])*F
        m = (q+np.roll(q,-1,axis=0))/2
        m[[1,3],1:] = np.array(middle)*F
        n = np.cross(q[1]-q[0], q[2]-q[0])
        spec = controls(q, n/np.linalg.norm(n)*(gauge*F/2))
        spec.mids = m
        add(name, spec, 'coons')

    # Bottom casting, patch 55, and the flatter rear gearbox floor.
    transverse('keel', [(.4528,-2.5),(.4528,2.83),(.742,2.83),(.742,-2.5)], .449)
    transverse('gearbox', [(.453,-2.878),(.453,-2.17),(.737,-2.17),(.737,-3.122)], .860)
    transverse('prow_base', [(.4666,2.81),(.4666,2.948),(.749,3.351),(.749,2.81)], .848)
    transverse('lower', [(.710,-3.10),(.710,3.292),(.9262,3.044),(.9262,-3.287)], .8715)
    transverse('upper', [(.924,-3.283),(.924,3.045),(1.478,2.086),(1.478,-2.675)], .864)
    # Lower bow is a single plane with a sharp triangular forward extension.
    slab('chin', [(-.848,.7489,3.351),(.848,.7489,3.351),(0,.9213,3.597)], [0,-.018,-.625])
    transverse('bridge', [(.741,2.28),(.746,3.349),(1.345,2.7),(1.345,2.28)],.236)
    # Deck between the two oblique glacis plates, including the driver's flat.
    slab('foredeck', [(-.753,1.478,2.07),(.753,1.478,2.07),(.728,1.478,2.146),(-.728,1.478,2.146)], [0,-.093,0])
    slab('brow', [(-.74,1.493,2.137),(.74,1.493,2.137),(.012,1.395,2.773),(-.012,1.395,2.773)], [0,-.172,0])

    for side, tag in [(1,'l_'),(-1,'r_')]:
        def part(name, points, d):
            slab(tag+name, points, d, side)
        def xy(name, points, z0, z1):
            part(name, [(x,y,z0) for x,y in points], [0,0,z1-z0])

        xy('chine', [(.43,.453),(.871,.710),(.871,.742),(.43,.742)], -2.244,2.823)
        tube(tag+'gear', (side*.773,.688,-2.769), (side*1.04,.688,-2.769),.297)
        # Glacis. Intersections of y + .3705 |x| + .5774 z = 2.9977
        # with the lower bow, driver shelf, shoulder and fender break.
        def front(x,z):
            return (x,2.9977-.3705*x-.5774*z,z)
        part('glacis', [front(-.001,3.593),front(.849,3.35),front(.849,2.055),front(-.001,2.773)], [0,-.175,-.177])
        part('cheek', [front(.836,2.074),front(.836,2.625),front(1.35,1.775),front(1.306,1.724)], [-.165,-.165,-.245])
        # Sponson and top return.
        part('shoulder', [(.855,1.082,-3.012),(.855,1.082,2.579),(1.40,1.399,1.704),(1.40,1.399,-2.659)], [-.552,.065,0])
        part('roof', [(.845,1.4779,-2.674),(.845,1.4779,2.093),(1.329,1.4779,1.748),(1.329,1.4779,-2.674)], [0,-.12,0])
        part('rear_corner', [(.822,1.178,-3.008),(.822,1.504,-2.646),(1.348,1.472,-2.682),(1.175,1.19,-2.995)], [-.048,-.014,.166])
        # Tool boxes with a steeply sloping outer face.
        xy('lockers', [(1.117,1.208),(1.579,1.208),(1.387,1.42),(1.117,1.242)], -2.658,1.778)
        # Forward and aft transitions from locker lids to track covers.
        part('wing', [(.876,1.215,2.534),(1.326,1.49,1.759),(1.581,1.213,2.241)], [0,-.044,0])
        part('wing_edge', [(1.329,1.487,1.741),(1.581,1.209,1.741),(1.581,1.209,2.254)], [-.042,-.012,0])
        part('tail_wing', [(.887,1.201,-2.977),(1.331,1.481,-2.679),(1.577,1.205,-2.973)], [0,-.039,.014])
        part('tail_edge', [(1.329,1.48,-2.673),(1.577,1.205,-2.972),(1.577,1.205,-2.627)], [-.034,-.016,0])
        part('apron', [(.78,1.215,2.56),(1.578,1.215,2.201),(1.578,1.208,2.88),(.78,1.208,2.88)], [0,-.023,0])
        transverse(tag+'fender_wall',[(1.20,2.54),(1.164,3.112),(.909,3.112),(1.147,2.54)],.023,side*.798)
        arch(tag+'front_roll', side,.778,1.58,(1.196,2.858),(1.08,3.231),(.826,3.445),.024)
        arch(tag+'rear_roll', side,.872,1.578,(1.196,-2.941),(1.097,-3.239),(.848,-3.405),.025)
        arch(tag+'flap', side,.878,1.572,(.923,-3.392),(.781,-3.451),(.607,-3.473),.018)
        xy('skirt', [(1.572,1.212),(1.645,1.065),(1.655,.99),(1.623,.99)],-2.996,2.685)
        part('fore_skirt', [(1.579,1.21,2.643),(1.579,1.158,3.112),(1.652,.846,3.112),(1.652,.991,2.643)],[-.026,0,0])
        part('fore_tip', [(1.581,1.158,3.10),(1.582,1.03,3.316),(1.58,.838,3.461),(1.655,.82,3.087)],[-.028,0,0])
        part('aft_skirt', [(1.577,1.204,-2.955),(1.58,1.103,-3.26),(1.579,.848,-3.428),(1.651,.815,-3.084)],[-.029,0,0])

        # Rear hatches and the two panels of spare links on the nose.
        h=np.array([.2933*side,1.194,-2.99])
        normal=np.array([0,.7426,-.6698])
        tube(tag+'hatch',h-normal*.024,h+normal*.018,.237)
        p=np.array([.224*side,1.089,3.14])
        a=np.array([.951*side,-.268,-.154])*.162
        b=np.array([0,-.5,.866])*.317
        n=np.array([.309*side,.824,.476])
        slab(tag+'links', [p-a-b,p+a-b,p+a+b,p-a+b],n*.105)

    transverse('engine', [(1.446,-2.698),(1.446,-.22),(1.514,-.22),(1.514,-2.623)],.958)
    transverse('grille', [(1.499,-2.63),(1.499,-.898),(1.579,-.898),(1.579,-2.587)],.954)
    transverse('rear_links', [(.661,-3.05),(.867,-3.234),(.765,-3.341),(.557,-3.151)],.322)
    tube('log',(1.611,1.365,-2.611),(1.611,1.365,.349),.110)
    for i,z in enumerate([-2.496,.169]):
        transverse('mount%d'%i,[(1.229,z-.021),(1.229,z+.021),(1.398,z+.021),(1.398,z-.021)],.095,1.508)
    tube('headlight',(.555,1.472,2.462),(.555,1.472,2.669),.096)
    tube('post',(.555,1.315,2.523),(.555,1.431,2.523),.041)
    return records
