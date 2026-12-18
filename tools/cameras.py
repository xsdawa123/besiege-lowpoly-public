# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Blender contact sheets, using local geometry and observed errors to find views."""
from pathlib import Path
import numpy as np,trimesh as tr,sys,os,argparse,json,subprocess
from scipy.spatial import cKDTree
from PIL import Image,ImageFont,ImageDraw
def error_regions(path,n):
    a=np.load(path)
    x,y=a['original'],a['model']
    pts=np.vstack([x,y]);dist=np.r_[cKDTree(y).query(x)[0],cKDTree(x).query(y)[0]]
    span=np.linalg.norm(np.ptp(pts,axis=0))
    mask=dist>np.quantile(dist,.95)
    if not mask.any():return []
    cells,ids=np.unique(np.floor((pts[mask]-pts.min(0))/(span/32)).astype(int),axis=0,return_inverse=True)
    cost=np.bincount(ids.flatten(),weights=dist[mask])
    chosen=[]
    for i in np.argsort(-cost):
        p=pts[mask][ids.flatten()==i].mean(0)
        if any(np.linalg.norm(p-q)<span*.13 for q in chosen):continue
        chosen.append(p)
        if len(chosen)>=n:break
    return [dict(name='error-'+str(j+1),box=[(p-span*.073).tolist(),(p+span*.073).tolist()]) for j,p in enumerate(chosen)]
def panel(d,labels,ids,name,w):
    h=round(w*.6)
    out=Image.new('RGB',(len(labels)*(w+5),58+(h+5)*len(ids)),'#162b34')
    try:font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',min(w//14,27))
    except OSError:font=ImageFont.load_default()
    for j,text in enumerate(labels):
        ImageDraw.Draw(out).text((j*(w+5)+20,9),text,font=font,fill='white')
        for r,i in enumerate(ids):
            out.paste(Image.open(d/str(j)/f'{i}.png').resize((w,h),Image.Resampling.LANCZOS),(j*(w+5),58+r*(h+5)))
    ImageDraw.Draw(out).text((out.width-20, 9), 'Besiege LowPoly · xsd', font=font, fill='#b3d8de', anchor='ra')
    out.save(d/(name+'.png'))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('src',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--model',required=True,type=Path);p.add_argument('--reference',type=Path)
    p.add_argument('--regions',type=Path);p.add_argument('--errors',type=Path);p.add_argument('--frame',type=Path)
    p.add_argument('--seed',default='review');p.add_argument('--count',type=int,default=3)
    p.add_argument('--blender',default=os.getenv('BLENDER','D:/steam/steam1/steamapps/common/Blender/blender.exe'))
    a=p.parse_args();d=a.out.resolve();d.mkdir(parents=True,exist_ok=False)
    paths=[a.src]+([a.reference] if a.reference else [])+[a.model]
    labels=['原始网格']+(['确认版'] if a.reference else [])+['流程生成']
    for j,path in enumerate(paths):
        if j==0:
            m=np.load(path);np.savez(d/'scene0.npz',v=m['v'],f=m['f'])
        else:
            m=tr.load(path,force='mesh',process=False)
            np.savez(d/f'scene{j}.npz',v=m.vertices,f=m.faces)
    load=lambda f: json.loads(f.read_text(encoding='utf-8-sig'))
    regions=[dict(name=k,box=v) for k,v in load(a.regions).items()] if a.regions else []
    if a.errors and a.count>0:regions+=error_regions(a.errors,a.count)
    config=dict(src=str(a.src.resolve()),models=[str(f.resolve()) for f in paths],seed=a.seed,regions=regions,frame=load(a.frame) if a.frame else None)
    (d/'job.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf8')
    with (d/'blender.log').open('wb') as fh:
        subprocess.run([a.blender,'-b','--factory-startup','-t','6','--python-exit-code','2','-P',str(Path(__file__).with_name('adaptive_render.py').resolve()),'--',str(d)],stdout=fh,stderr=subprocess.STDOUT,check=True)
    camera=load(d/'cameras.json')
    panel(d,labels,range(8),'overall',1000)
    for i in range(0,len(regions),3):panel(d,labels,range(8+2*i,8+2*min(i+3,len(regions))),f'local{i//3}',1000)
    n=8+2*len(regions)
    if len(camera['shots'])>n:panel(d,labels,range(n,len(camera['shots'])),'sections',780)
    panel(d,labels,[0,8,10] if len(regions)>1 else [0,1,3],'preview',535)
    print(len(camera['shots']),'shots',camera['warnings'])
if __name__=='__main__':main()
