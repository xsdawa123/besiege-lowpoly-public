import numpy as np,moderngl as gl,sys,json
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
from normals19 import raw,unit
ctx=gl.create_standalone_context()
pr=ctx.program(vertex_shader="""#version 330
in vec3 pos;in vec3 normal;
out vec3 N;
uniform vec3 view,right,up,center;
void main(){
 vec3 p=pos-center;
 gl_Position=vec4(dot(right,p)/1.63,dot(up,p)/.69,-dot(p,view)/4.,1.);
 N=normal;
}
""",fragment_shader="""#version 330
in vec3 N;
uniform vec3 view,right,up;
uniform float sweep;
out vec4 color;
void main(){
 vec3 n=normalize(N);
 vec3 h=normalize(.86*view+.54*up+sweep*right);
 vec3 l=reflect(-view,h);
 float a=.15+.66*max(dot(n,l),0.)+.11*max(n.y,0.);
 float b=.3*pow(max(dot(n,h),0.),24.);
 color=vec4(vec3(.63,.73,.53)*a+b*vec3(.92,.94,.82)+vec3(.012,.014,.08),1);
}
""")
w,h=1120,474
fb=ctx.simple_framebuffer((w*2,h*2));fb.use();ctx.enable(gl.DEPTH_TEST)
def drawing(assembly,origin,ax,sweep):
 rec=json.loads(Path(assembly+'/skins.json').read_text())['records']
 v=[]
 if origin:
  for k,p,n,t in raw(origin):
   i=int(k.split('_')[-1])
   if i not in [101,103,105,107,111,113,115,117]:continue
   a=rec[f'part_{i:03}']['spec']
   v.append(np.c_[(p*a['scale']+a['pos'])/2.5,n][t.ravel()])
 else:
  import trimesh as tr
  sc=tr.load(assembly+'/back.glb',force='scene')
  for i in (101,103,105,107,111,113,115,117):
   m=sc.geometry[f'part_{i:03}']
   for faces in [m.faces[m.faces.max(1)<36],m.faces[m.faces.min(1)>=36],m.faces[(m.faces.max(1)>=36)&(m.faces.min(1)<36)]]:
    x=m.vertices[faces]
    z=np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0])
    ns=np.zeros_like(m.vertices)
    for j in range(3):np.add.at(ns,faces[:,j],z)
    v.append(np.c_[m.vertices,unit(ns)][faces.ravel()])
 buf=ctx.buffer(np.vstack(v).astype('f').tobytes());vao=ctx.vertex_array(pr,[(buf,'3f 3f','pos','normal')])
 fb.clear(.17,.24,.29)
 view=unit(np.asarray(ax,float));r=unit(np.cross(view,[0,1,0]));up=np.cross(r,view)
 for k,val in [('center',[0,1.79,.785]),('view',view),('right',r),('up',up)]:pr[k].value=tuple(val)
 pr['sweep'].value=sweep
 vao.render()
 im=Image.frombytes('RGB',fb.size,fb.read(components=3)).transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize((w,h),Image.Resampling.LANCZOS)
 buf.release();vao.release()
 return im
new=sys.argv[1]
for k,(ax,u) in enumerate([((-.92,.16,.35),0),((1,.18,.05),-.21),((.69,.16,-.72),.12)]):
 a=Image.new('RGB',(w,h*2+6),'#101018')
 for i,(f,b) in enumerate([('IS-3_R2_150','normals19'),(new,sys.argv[2] if len(sys.argv)>2 else None)]):
  pic=drawing(f,b,ax,u);a.paste(pic,(0,i*(h+6)))
 draw=ImageDraw.Draw(a)
 for i,s in enumerate(['R2','R3']):draw.text((18,12+i*(h+6)),s,font=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',23),fill='#ffffff')
 a.save(new+f'/side{k}.png')
