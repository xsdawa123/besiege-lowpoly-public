"""Read normals from the generated Unity meshes, not the thickness directions."""
from experiment import *
import verify,subprocess,hashlib
from collections import defaultdict
dest=HERE/'seams'
dest.mkdir(exist_ok=True)
original=HERE/'ten/CurvedShell_10.bsg'
bench=HERE.parent/'work/surface_math/seam_bench'
bench.mkdir(parents=True,exist_ok=True)

def probe(files):
    cases=[(f's{j}_{i}',s) for j,bsg in enumerate(files) for i,(_,s) in enumerate(read_bsg(bsg))]
    verify.bench=bench
    (bench/'inputs.txt').write_text(''.join(verify.encode(k,v) for k,v in cases),encoding='ascii')
    source=HERE.parent/'surface_math'
    script=(source/'probe.ps1').read_text().replace(
        '$root=Split-Path $PSScriptRoot',"$root='"+str(HERE.parent)+"'").replace(
        r'work\surface_math\bench',str(bench.relative_to(HERE.parent)))
    (bench/'run.ps1').write_text(script,encoding='utf-8-sig')
    code=(source/'probe.cs').read_text().replace('var mesh=view.filter.sharedMesh;',
        '''var mesh=view.filter.sharedMesh;
        using(var uvlog=new StreamWriter("uv.txt",true)){
            uvlog.WriteLine(fields[0]+" "+mesh.vertexCount);
            foreach(var uv in mesh.uv)uvlog.WriteLine(F(uv.x)+" "+F(uv.y));
        }
        using(var log=new StreamWriter("lighting.txt",true)){
            log.WriteLine(fields[0]);
            var verts=mesh.vertices;
            var normals=mesh.normals;
            for(int h=0;h<verts.Length;h++)log.WriteLine(V(verts[h])+" "+V(normals[h]));
            log.WriteLine("i "+string.Join(" ",Array.ConvertAll(mesh.triangles,i=>i.ToString())));
        }''')
    (bench/'probe.cs').write_text(code)
    (bench/'lighting.txt').write_text('')
    (bench/'uv.txt').write_text('')
    subprocess.run(['powershell','-NoProfile','-ExecutionPolicy','Bypass','-File',str(bench/'run.ps1')],check=True)
    r=verify.compare(cases)
    r['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                 [*files,bench/'Bench_Data/Managed/Assembly-CSharp.dll',bench/'inputs.txt',bench/'results.txt',bench/'lighting.txt',bench/'uv.txt']}
    (dest/'unity.json').write_text(json.dumps(r,indent=2))
    print(r)

def unpack():
    lines=iter((bench/'lighting.txt').read_text().splitlines())
    for case in lines:
        rows=[]
        for line in lines:
            if line.startswith("i "):break
            rows.append(line.split())
        pts=np.array(rows,float)
        yield case,pts[:,:3],pts[:,3:],np.array(line.split()[1:],int).reshape(-1,3)

def normal_test():
    for case,p,n,i in unpack():
        a,b,c=p[i].transpose(1,0,2)
        v=np.cross(b-a,c-a)
        for mode in ['area','unit']:
            normal=np.zeros_like(p)
            if mode=='unit':v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9)
            for x in i.T:np.add.at(normal,x,v)
            print(case,mode,np.percentile(np.linalg.norm(normalized(normal)-n,axis=1),[50,95,100]))
        if case.endswith('2'):break

if __name__=='__main__':
    probe([original]+[Path(p) for p in sys.argv[1:]])
    normal_test()
