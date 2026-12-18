using System;
using System.IO;
using System.Globalization;
using System.Reflection;
using System.Runtime.Serialization;
using UnityEngine;

// The isolated Unity scene has a component named HingeProbe.
public class SurfaceView : BlockVisualController {
    public MeshFilter filter;
    public override MeshFilter MeshFilter {get{return filter;}}
}

public class HingeProbe : MonoBehaviour {
    const BindingFlags flags=BindingFlags.NonPublic|BindingFlags.Instance|BindingFlags.Public;
    static GameObject Blank(){
        var g=new GameObject();g.SetActive(false);return g;
    }
    static string[] fields;
    static int cursor;
    static float Next(){return float.Parse(fields[cursor++],CultureInfo.InvariantCulture);}
    static Vector3 ReadV(){return new Vector3(Next(),Next(),Next());}
    static string F(float x){return x.ToString("R",CultureInfo.InvariantCulture);}
    static string V(Vector3 v){return F(v.x)+" "+F(v.y)+" "+F(v.z);}
    static void Run(string line,Machine machine,StreamWriter w) {
        fields=line.Split(' ');cursor=1;
        int n=(int)Next(), mask=(int)Next();
        var s=Blank().AddComponent<BuildSurface>();
        s.SetParentMachine(machine);
        s.Position=ReadV();s.Rotation=new Quaternion(Next(),Next(),Next(),Next());
        s.Scale=ReadV();s.version=(int)Next();
        s.thickSlider=(MSlider)FormatterServices.GetUninitializedObject(typeof(MSlider));
        typeof(MSlider).GetField("_value",flags).SetValue(s.thickSlider,Next());
        s.currentType=new BuildSurface.SurfaceMaterialType();
        s.isValid=true;
        var view=Blank().AddComponent<SurfaceView>();
        view.filter=view.gameObject.AddComponent<MeshFilter>();
        s.VisualController=view;
        var nodes=new BuildNodeBlock[n];
        for(int i=0;i<n;i++){
            var node=nodes[i]=Blank().AddComponent<BuildNodeBlock>();
            node.SetParentMachine(machine);
            node.transform.position=node.Position=ReadV();
        }
        s.edges=new BuildEdgeBlock[n];
        w.WriteLine("case "+fields[0]);
        for(int i=0;i<n;i++){
            var e=s.edges[i]=Blank().AddComponent<BuildEdgeBlock>();
            e.SetParentMachine(machine);e.isValid=true;
            bool rev=(mask&(1<<i))!=0;
            e.startNode=nodes[rev?(i+1)%n:i];
            e.endNode=nodes[rev?i:(i+1)%n];
            e.transform.position=e.Position=ReadV();
            if(!e.UpdateEdge())throw new Exception("edge not updated");
            w.WriteLine("edge "+i+" "+(e.isStraight?1:0)+" "+F(e.Length)+" "+F(e.Angle));
            for(int j=0;j<=32;j++)w.WriteLine("e "+V(e.Interp(j/32f)));
        }
        Type ty=typeof(BuildSurface);
        ty.GetMethod("UpdateNodes",flags).Invoke(s,null);
        ty.GetMethod("CreateSurfaceInfo",flags).Invoke(s,null);
        var info=(SurfaceInfo)ty.GetField("info",flags).GetValue(s);
        w.WriteLine("grid "+info.Width+" "+info.Height);
        var get=ty.GetMethod("GetPointOnSurface",flags);
        for(int j=0;j<=12;j++)for(int i=0;i<=12;i++)
            w.WriteLine("p "+V((Vector3)get.Invoke(s,new object[]{i/12f,j/12f})));
        foreach(var vertex in info.Vertices)w.WriteLine("v "+V(vertex.Position)+" "+V(vertex.Normal));
        ty.GetMethod("GenerateMesh",flags).Invoke(s,null);
        var mesh=view.filter.sharedMesh;
        w.WriteLine("mesh "+mesh.vertexCount+" "+mesh.triangles.Length);
        foreach(var n1 in mesh.normals)w.WriteLine("n "+V(n1));foreach(var p in mesh.vertices)w.WriteLine("m "+V(p));
        w.WriteLine("indices "+string.Join(" ",Array.ConvertAll(mesh.triangles,i=>i.ToString())));
    }
    void Start(){
        using(var w=new StreamWriter("results.txt")){
            try {
                var machine=Blank().AddComponent<Machine>();
                machine.isLocalMachine=false;
                foreach(string line in File.ReadAllLines("inputs.txt"))
                    if(line.Length>0)Run(line,machine,w);
                w.WriteLine("done");
            }catch(Exception ex){w.WriteLine(ex);}
        }
        Application.Quit();
    }
}
