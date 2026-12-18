"""Smoke test adaptive cameras on unequal shapes and transformed mesh inputs."""
import numpy as np
from autoview import frame, overview, fit, select
from scipy.spatial.transform import Rotation
import trimesh as tr

def main():
    R=Rotation.from_rotvec([1.1,-.8,2.3]).as_matrix()
    positive=[]
    for length,width,tip in [(6,3,3),(4,2.6,1),(8,2,5)]:
        base=tr.creation.box([width,1,length])
        house=tr.creation.box([width*.6,.8,1.8]).apply_translation([0,.9,length*.13])
        rod=tr.creation.box([.2,.2,tip+length*.5]).apply_translation([0,.85,(tip+length*.5)/2])
        tri=tr.util.concatenate([base,house,rod]).triangles.copy()
        moved=tri@R*1.71+[6,-8,2]
        axis,_=frame(tri);rotated,_=frame(moved)
        assert np.allclose(rotated,axis@R,atol=1e-5)
        def views(t,a,key):
            v=list(overview(t,a,key))
            assert len(v)==8
            for _,d in v:
                assert fit(t.reshape(-1,3),d,a)['extent']<=.880001
            return np.array([d for _,d in v])
        original=views(tri,axis,'trial')
        assert np.allclose(original@R,views(moved,rotated,'trial'),atol=1e-5)
        assert not np.allclose(original,views(tri,axis,'holdout'))
        assert np.allclose(select(tri,axis,'trial')@R,select(moved,rotated,'trial'),atol=1e-5)
        positive.append(original[0])
    assert np.max(np.ptp(np.array(positive),axis=0))>.035
    assert frame(tr.creation.box().triangles)[1]
    print('PASS: framing, aspect, changed seed, transformed views, bidirectional probes and ambiguity')
if __name__=='__main__':main()
