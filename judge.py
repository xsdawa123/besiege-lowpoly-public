"""Withheld models opened only after digest has been sealed. Never modifies generated output."""
import sys
from pathlib import Path
sys.path.insert(0,'tools')
from parts import digest
from hybridfit.codec import load,dump
from residual import readback
from optics import *
from inspect_run import image
def main():
    p,out,ref,target=map(Path,sys.argv[1:5])
    target.mkdir(exist_ok=False)
    r=load(out/'history.json')
    assert r['status']=='sealed' and r['output']['sha']==digest(out/'selected/skins.json')
    assert r['inputs'][str(p/'input/mesh.npz')]==digest(p/'input/mesh.npz')
    assert digest(out/'selected/all.glb')==load(out/'selected/skins.json')['glb_sha256']
    manifest=dict(generated=r['output']['sha'],reference=digest(ref/'skins.blocks.xml'),test=digest(Path(__file__)),source=digest(p/'input/mesh.npz'))
    dump(target/'seal.json',manifest)
    obj=raw_mesh(p)
    sc=[tr.util.concatenate(readback(t)[0]) for t in [ref,out/'selected']]
    roles=load(out/'selected/plan.json')
    parts={t['name']:raw_mesh(p,t['select']['group']) for t in roles}
    focus=parts[sys.argv[5]]
    length=round(np.max(obj.extents)/10,2)
    results={}
    for label,m in [('overall',obj),('turret',focus)]:
        rec=score(obj,m,sc,'unseen-'+digest(p/'input/input.json')[:16]+label,330,6)
        rec['difference']=assess(*rec['summary'],length)
        results[label]=rec
        print(label,rec['summary'],rec['difference'],flush=True)
        dump(target/'results.json',results)
    angles=select(obj.triangles,frame(obj.triangles)[0],'illustrate',52)
    def eye(orientation):
        return max([i*s for i in angles for s in [1,-1]],key=lambda x:unit(orientation)@x)
    b=focus.bounds;d=b[1]-b[0];c=b.mean(0)
    local=np.array([c-d*[.36,.37,.11],c+d*[.36,.44,.61]])
    frames=[(obj.bounds,eye([1,.38,.54])),(b,eye([1,.13,.16])),(local,eye([.45,.59,1.])),(b,eye([-.94,.08,-.7]))]
    image([obj]+sc,frames,target/'compare.jpg',840,['原始网格',(sys.argv[6] if len(sys.argv)>6 else '标准')+' 回读','盲测回读'])
    from PIL import Image
    x=Image.open(target/'compare.jpg')
    x.thumbnail((1420,1500));x.save(target/'preview.jpg',quality=94)
    assert digest(out/'selected/skins.json')==manifest['generated']
    if any(r['difference']['failed'] for r in results.values()):raise SystemExit(2)
if __name__=='__main__':main()
