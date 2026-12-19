"""Independently check subdivided XML surfaces against the 8-corner authoring prisms."""
from pathlib import Path
from relief import load,dump,meshes,verify,partition,digest
from scipy.spatial import cKDTree
import numpy as np, sys
import trimesh as tr

def check(root,old,out):
    candidate=out/'candidate'
    rows,ids=partition(out/'project/inventory',out/'project/plan.json')
    A=meshes(candidate/'all.glb')
    B=meshes(candidate/'readback.glb')
    previous=meshes(old/'readback.glb')
    keys=verify(root,rows,ids,A,candidate/'all.glb')
    report={'file':digest(candidate/'readback.glb'),'prisms':[]}
    before=load(old/'skins.json')['records'];after=load(candidate/'skins.json')['records']
    for i in keys:
        for k in rows[int(i)]['units']:
            u,m=A[k],B[k]
            assert before[k]==after[k]
            assert np.array_equal(previous[k].vertices,m.vertices) and np.array_equal(previous[k].faces,m.faces)
            corners=np.unique(u.vertices,axis=0)
            assert len(corners)==8 and m.is_volume
            # Both directions. Include triangle interiors, so internal caps cannot count as surface.
            def dist(x,y):
                points=np.vstack((x.vertices,x.triangles_center,x.vertices[x.edges_unique].mean(1)))
                return float(tr.proximity.closest_point_naive(y,points)[1].max())
            err=max(dist(u,m),dist(m,u))
            match=float(cKDTree(m.vertices).query(corners)[0].max())
            assert max(err,match)<1.e-5 and abs(u.volume-m.volume)/u.volume<1.e-4
            report['prisms'].append(dict(name=k,corners=8,vertices=len(m.vertices),corner_error=match,surface_error=err,unchanged=True))
    union=tr.boolean.union(list(B.values()),engine='manifold')
    assert union.is_volume and union.body_count==1
    report.update(watertight=True,volume=float(union.volume),body_count=1)
    dump(out/'track-readback.json',report)
    print(len(report['prisms']),max(x['surface_error'] for x in report['prisms']),report['volume'])
if __name__=='__main__':check(*map(Path,sys.argv[1:]))
