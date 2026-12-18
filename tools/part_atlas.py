# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Create a portable source/candidate atlas with true plane intersections."""
import base64,html,sys,json,io
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
def section(t,axis,h):
 q=t[:,:,axis]-h
 keep=(q.min(1)<0)&(q.max(1)>=0)
 q=q[keep];t=t[keep]
 i,j=np.nonzero((q<0)!=(np.roll(q,-1,axis=1)<0))
 k=(j+1)%3
 a=t[i,j];b=t[i,k]
 return (a+(b-a)*(q[i,j]/(q[i,j]-q[i,k]))[:,None]).reshape(-1,2,3)
def sheets(folder,item):
 i=item['id']
 a=np.load(folder/f'{i}.npz');src=a['src'];dst=a['dst']
 lo,hi=np.array(item['bounds']);board=Image.new('RGB',(900,780),'#15222c')
 draw=ImageDraw.Draw(board)
 cuts={}
 for axis in range(3):
  xy=[j for j in range(3) if j!=axis]
  for k,f in enumerate([.25,.5,.75]):
   x=300*k;y=260*axis
   h=lo[axis]+f*(hi[axis]-lo[axis])
   pair=[section(t,axis,h) for t in [src,dst]]
   key='XYZ'[axis]+str(int(f*100))
   draw.text((x+7,y+5),f'{key}   {h:.5g}    {len(pair[0])} / {len(pair[1])}',fill='white')
   for name,c in zip(['src','dst'],pair):cuts[key+name]=c
   p=np.vstack(pair).reshape(-1,3)[:,xy]
   if not len(p):
    draw.text((x+94,y+124),'NO CROSSING',fill='#ffa550');continue
   center=(p.max(0)+p.min(0))*.5;scale=min(np.array([278,220])/np.maximum(np.ptp(p,axis=0),1e-12))
   for layer,lines in enumerate(pair):
    data=(lines[:,:,xy]-center)*[scale,-scale]+[x+150,y+140]
    for v in data:draw.line(tuple(v.ravel()),fill=['#ffa550','#48dcff'][layer],width=[3,1][layer])
 board.save(folder/f'cut{i}.png')
 np.savez_compressed(folder/f'cut{i}.npz',**cuts)
def embed(p):
 return '<img loading="lazy" src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">'
def fmt(v):return ' × '.join(f'{q:.5g}' for q in v)
def main(d,out):
 data=json.loads((d/'measure.json').read_text(encoding='utf8'))
 body=[];nav=[]
 for item in data:
  i=item['id'];name=html.escape(item['name']);sheets(d,item)
  def span(obj):
   lo,hi=np.array(obj['bounds']);return fmt(hi-lo)
  unit=span(item['candidate']) if 'candidate' in item else '未配对'
  nav.append(f'<a href="#p{i}">{i:02d} {name}</a>')
  body.append(f'<section id="p{i}"><h2>{i:02d}　{name}</h2><p>原模 {span(item)}　 ·　候选 {unit}　 ·　{item["faces"]} 个源三角面</p><div>'+embed(d/f'{i}.png')+embed(d/f'cut{i}.png')+'</div><a href="#index">回到目录 ↑</a></section>')
 out.write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>逐部位几何检查</title>
<style>body{background:#101b22;color:#e6efed;font:16px/1.7 system-ui;max-width:1480px;margin:auto;padding:3vw}nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:6px}a{color:#a9e9d8;text-decoration:none;background:#20313b;padding:5px}section{border-top:1px solid #37515c;padding:1rem 0;margin-top:2rem}div{display:grid;grid-template-columns:36% 63%;gap:1%;align-items:start}img{width:100%}summary{cursor:pointer}p{color:#cee0e8}@media(max-width:740px){div{display:block}}</style>
<h1 id="index">逐部位几何检查 · '''+str(len(data))+''' 项</h1>
<p>自动测量草案，部位配对需要人工或 AI 复核。未配对表示此项没有指定候选件，可能已并入其他部位。单击目录跳转。</p>
<p>左图按原模、候选、叠图排列。橙色仅原模命中，蓝色仅候选命中，紫色表示同一射线首个命中点的深度相差超过两个像素对应的模型长度。颜色用于定位，不能直接判定错误。只有原模时只看原模行。</p>
<p>右图为同坐标截面，橙线原模、蓝线候选。按 X、Y、Z 三行排列，每行从左至右位于原件轴向范围的 25%、50%、75%。数值为截面坐标及两边的交线段数。空截面需检查间隙、薄片或截面方向。尺寸按 XYZ 排列，沿用原模单位。</p>
<nav>'''+''.join(nav)+'</nav>'+''.join(body)+'</html>',encoding='utf8')
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))
