"""Small geometry regressions for foreground surfaces, openings and channels."""
from interfaces import project,compare
import numpy as np
def panel(l,r,h=2):
    a,b,c,d=[(x,h,z) for x,z in [(l,0),(l,1),(r,1),(r,0)]]
    return [[a,b,c],[a,c,d]]
def main():
    cfg=dict(name='break',origin=[0,0,0],col=[1,0,0],row=[0,0,1],step=.01,
             size=[100,100],tolerance=.05,min_span=.15)
    def view(geo):
        return project(np.array(geo),cfg)
    full=view(panel(0,1))
    split=panel(0,.49)+panel(.51,1)
    gap=view(split)
    deep=view(split+panel(0,1,1))
    assert compare(full,full,cfg)[0]['flags']==[]
    assert compare(full,view(panel(0,.5)+panel(.5,1)),cfg)[0]['flags']==[]
    assert compare(full,gap,cfg)[0]['missing']==200
    assert compare(full,deep,cfg)[0]['deep']==200
    assert compare(full,deep,cfg)[0]['flags']==['loss']
    assert compare(gap,full,cfg)[0]['flags']==['fill']
    cfg['channel']=dict(columns=[[5,25],[44,56],[70,90]],max_error=.015)
    recess=view(panel(0,.4)+panel(.6,1)+panel(.4,.6,1.96))
    assert compare(recess,full,cfg)[0]['flags']==['channel']
    assert compare(recess,recess,cfg)[0]['flags']==[]
    assert 'channel' in compare(recess,view(panel(0,.4)+panel(.6,1)),cfg)[0]['flags']
    cfg.update(origin=[1,0,0],col=[-1,0,0])
    assert np.allclose(view(split+panel(0,1,1)),-1)
    print('PASS: common edge, gap, recessed backing, overfill, lost channel, retained channel, empty channel, reverse view')
if __name__=='__main__':main()
