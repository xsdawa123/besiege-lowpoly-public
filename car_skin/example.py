"""A synthetic coupe for the tutorial. No private input, templates or game install."""
from pathlib import Path
import argparse
from coach import Car
from preview import render_save
from audit import audit

def coupe():
    c=Car()
    # Three independent panes. Named corners are reused by the roof and pillars.
    a=[695,735,-940]
    b=[555,1110,-170]
    d=[575,1104,515]
    e=[705,761,815]
    c.band('windshield',a,b,'glass',bows={0:[0,722,-1080],2:[0,1150,-202]},group='windows')
    c.panel('side_window',[a,b,d,e],'glass',pair=True,group='windows',
            bows={1:[557,1128,175],2:[648,913,637],3:[724,742,-90]})
    c.band('roof',b,d,bows={2:[0,1140,522]})
    hood=[680,451,-1990]
    deck=[690,685,1900]
    c.band('bonnet',hood,a,bows={0:[0,438,-2050],1:[701,649,-1465],3:[-701,649,-1465]})
    c.panel('pillar',[[677,732,-948],[709,736,-936],[562,1113,-168],[543,1114,-174]],
            'trim',mm=11,pair=True)
    c.band('rear_deck',d,e)
    c.band('tail_top',e,deck)
    # A longitudinal shoulder crease. Never reuse a smoothing arc across the crease.
    nose=[837,432,-1930]
    door=[897,727,-1000]
    lip=[924,708,695]
    tail=[890,670,1855]
    for i,(p,q,r,s) in enumerate([(hood,a,door,nose),(a,e,lip,door),(e,deck,tail,lip)]):
        c.panel('shoulder'+str(i),[p,q,r,s],pair=True)
    low=[820,188,-1930]
    sill=[852,188,-985]
    bottom=[879,188,990]
    aft=[842,188,1850]
    c.panel('front_quarter',[nose,door,sill,low],pair=True,bows={0:[904,691,-1465]})
    c.panel('rear_quarter',[lip,tail,aft,bottom],pair=True,bows={0:[948,732,1265]})
    # Outer mouth -> rolled edge -> single recessed wall -> door return.
    l=[890,692,685]
    u=[850,217,978]
    i=[793,675,655]
    j=[767,220,947]
    c.panel('roll',[lip,bottom,u,l],pair=True,bows={0:[930,472,881],2:[891,464,865]})
    c.panel('duct',[l,u,j,i],'void',pair=True,group='inlet',bows={2:[787,453,839]})
    c.panel('door',[door,i,j,sill],pair=True)
    c.panel('upper_return',[door,lip,l,i],pair=True)
    c.panel('lower_return',[sill,j,u,bottom],pair=True)
    # Separate blade and flared foot. Sink the root into the sill.
    f=[875,205,810]
    g=[873,205,479]
    c.panel('blade',[g,[865,464,465],[872,464,570],f],'carbon',mm=14,pair=True)
    c.panel('foot',[f,g,[875,179,411],[886,179,888]],'carbon',mm=18,pair=True)
    c.band('floor',[858,184,-1920],[880,184,1850],'carbon',mm=16)
    c.panel('sill',[sill,bottom,[904,178,1005],[885,178,-1010]],'carbon',mm=22,pair=True)
    c.band('nose',hood,low)
    c.panel('nose_corner',[hood,nose,low],pair=True)
    c.band('splitter',[855,185,-2080],[858,184,-1920],'carbon',mm=17)
    c.panel('light',[[501,536,-1765],[667,545,-1745],[658,494,-1890],[589,489,-1900]],
            'lamp',pair=True,mm=32)
    t=[828,565,1909]
    v=[813,340,1792]
    c.band('brake_strip',deck,t,'red')
    c.band('rear_recess',t,v,'void')
    c.band('diffuser',v,aft,'graphite')
    c.panel('tail_top_corner',[tail,deck,t],pair=True)
    c.panel('tail_cut',[tail,t,v,aft],pair=True)
    c.band('underside',[880,184,1850],[883,244,1995],'carbon',mm=16)
    c.axle('front_tyre',804,316,-1244,315,237)
    c.axle('rear_tyre',813,336,1270,335,281)
    return c

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out')
    out=Path(p.parse_args().out)
    out.mkdir(exist_ok=False,parents=True)
    path=out/'coupe.bsg'
    report=coupe().save(path,80,palette={'body':(222,128,42)})
    render_save(path,out/'coupe.png',width=950)
    check=audit(path,80)
    print(report['parts'],check['normal_suspects'],check['smaller'])
