"""Signed folds vs continuous roll on registered OBJ and read-back BSG depth profiles."""
from argparse import ArgumentParser
from pathlib import Path
import json
import numpy as np
from PIL import ImageDraw
from shape_check import source, model
from style_review import View, digest

COLORS={'ridge':'#f43038','valley':'#fa9304','smooth':'#008c9b','step':'#7947bd'}
EYES={'top':[0,1,0],'right':[0,.41,1],'left':[0,.41,-1]}

def classify(depth,normal,valid,pitch):
    """Rows run across the fold. Columns are independent stations. Units mm, degrees."""
    z=np.where(valid,depth,0.)
    def at(q,i):
        return np.roll(q,-i,axis=0)
    def turn(a,b):
        k=(b-a)*pitch
        return np.degrees(np.arctan2(at(z,-a)-at(z,-b),k)-np.arctan2(at(z,b)-at(z,a),k))
    def clear(half):
        ok=valid.copy()
        for i in range(-half,half):
            ok &= at(valid,i)&at(valid,i+1)&(np.abs(at(z,i)-at(z,i+1))<2.6*pitch)
        ok[:half]=False
        ok[-half:]=False
        return ok
    # Normal turns localize bevels. A broad arc turns by a much smaller fraction
    # of the wide angle in the narrow window. A face split alone cannot create a fold.
    near,wide=turn(1,5),turn(3,15)
    tilt=np.degrees(np.arctan2(normal[...,0],normal[...,1]))
    jump=at(tilt,3)-at(tilt,-3)
    span=at(tilt,10)-at(tilt,-10)
    narrow=clear(5)
    broad=clear(15)
    reliable=narrow&(normal[...,1]>.38)&(at(normal[...,1],-3)>.32)&(at(normal[...,1],3)>.32)
    abrupt=(abs(near)>=1.5)&(near*jump>0)&(abs(jump)>=.45*abs(near))
    sharp=reliable&abrupt&((broad&(abs(near)>.57*abs(wide))&
          (abs(jump)>.48*abs(span))) | ((abs(near)>8)&~broad) |
          ((abs(near)>9)&(abs(jump)>.8*abs(near))&(abs(near)>.46*abs(wide))))
    smooth=broad&reliable&~sharp&(abs(wide)>2)&(abs(near)<.48*abs(wide))&(abs(jump)<.53*abs(span))
    # Depth steps include occlusions: never score them as panel creases.
    step=valid&at(valid,1)&(abs(at(z,1)-z)>=2.6*pitch)
    step[-1]=False
    return np.where(sharp,near,0.),smooth,step

def peaks(fold,gap=6):
    result=[]
    for col in fold.T:
        keep=[]
        for j in sorted(np.flatnonzero(col),key=lambda j:-abs(col[j])):
            if all(abs(k-j)>gap for k in keep):
                keep.append(int(j))
        result.append(keep)
    return result

def tracks(fold,stride,min_count=5,*,depth=None,pitch=1.):
    """Match like-signed local maxima to the continuation of an existing line."""
    runs=[]
    for i,choices in enumerate(peaks(fold)):
        offers=[]
        for k,run in enumerate(runs):
            u,j=run[-1]
            if i-u>2:continue
            slope=0 if len(run)<2 else (j-run[-2][1])/(u-run[-2][0])
            for v in choices:
                if fold[v,i]*fold[j,u]<=0:continue
                if depth is not None and abs(depth[v,i]-depth[j,u])>2*stride*pitch*(i-u):
                    continue
                dist=abs(v-j-slope*(i-u))
                if dist<stride*(1.25 if len(run)<2 else .85)*(i-u):
                    offers.append((dist+2*(i-u-1),k,v))
        taken=set()
        for _,k,v in sorted(offers):
            if v not in taken and runs[k][-1][0]<i:
                runs[k].append((i,v))
                taken.add(v)
        for v in choices:
            if v not in taken:runs.append([(i,v)])
    return sorted([r for r in runs if len(r)>=min_count],key=len,reverse=True)

def match(row,col,fold,depth,height,angle,pitch):
    """Require the right sign, substantial turn and similar position AND depth."""
    r=max(2,round(36/pitch))
    cand=np.arange(max(0,row-r),min(row+r+1,len(fold)))
    cand=cand[(fold[cand,col]*np.sign(angle)>=max(1.4,abs(angle)*.4))&
              (abs(depth[cand,col]-height)<=50)]
    return int(cand[np.argmin(abs(cand-row))]) if len(cand) else None

def profiles(v,b,across,stride):
    d,n,ids=b
    t=0 if across else 1
    if across:
        d,n,ids=d.T,n.transpose(1,0,2),ids.T
    ix=np.arange(stride//2,d.shape[1],stride)
    depth=d[:,ix]
    direct=n[:,ix]@v.basis[[t,2]].T
    return ix,depth,ids[:,ix],*classify(depth,direct,ids[:,ix]>=0,1/v.scale)

def project_lines(v,b,draw,across=False,target=None,reverse=False):
    pitch=1/v.scale
    stride=max(4,round(30/pitch))
    ix,z,owners,fold,smooth,step=profiles(v,b,across,stride)
    def xy(i,j):
        return (int(j),int(ix[i])) if across else (int(ix[i]),int(j))
    if target is not None:
        _,other,parts,f2,roll,_=profiles(v,target,across,stride)
    if not across:
        for j,i in zip(*np.nonzero(smooth)):
            if j%3==0:draw.point(xy(i,j),fill=COLORS['smooth'])
    for j,i in zip(*np.nonzero(step)):
        draw.point(xy(i,j),fill=COLORS['step'])
    lines=[]
    for run in tracks(fold,stride,depth=z,pitch=pitch):
        col,row=np.array(run).T
        angle=fold[row,col]
        kind='ridge' if np.median(angle)>0 else 'valley'
        points=np.array([xy(i,j) for i,j in run])
        uv=(points-[v.w/2,v.h/2])*pitch+v.frame[0]
        world=np.c_[uv,z[row,col]]@v.basis
        xyz=np.round(world[:,[2,1,0]]*[1,1,-1],1)
        item=dict(kind=kind,direction='across' if across else 'along',
                  angle_deg=round(float(np.median(angle)),2),xyz_mm=xyz.tolist(),
                  samples=len(run))
        draw.line(list(map(tuple,points.tolist())),fill=COLORS[kind],width=3)
        if target is not None:
            missing=[];hits=[];last=0;longest=0;affected=set();joins={}
            for k,(i,j) in enumerate(run):
                m=match(j,i,f2,other,z[j,i],fold[j,i],pitch)
                if m is None:
                    # On the return pass, only mark a measured smooth original.
                    # Gaps, glass boundaries and occluded layers are inconclusive.
                    if reverse and (not roll[j,i] or abs(other[j,i]-z[j,i])>50
                                    or abs(fold[j,i])<4):
                        last=0
                        continue
                    missing.append(k)
                    if k and i-run[k-1][0]!=1:last=0
                    last+=1
                    longest=max(longest,last)
                    ids=owners if reverse else parts
                    affected.update(int(x) for x in ids[max(0,j-2):j+3,i] if x>=0)
                    x,y=xy(i,j)
                    draw.ellipse((x-3,y-3,x+3,y+3),fill='#bd0084' if reverse else '#222535',outline='white')
                else:
                    hits.append(round(float(f2[m,i]),2))
                    if not reverse and 3<=m<len(f2)-3:
                        pair=tuple(sorted(map(int,parts[[m-3,m+3],i])))
                        if pair[0]>=0 and pair[0]!=pair[1]:
                            joins.setdefault(pair,[]).append(k)
                    last=0
            if reverse:
                item.update(extra_on_roll_indices=missing,max_extra_run_mm=round(longest*stride*pitch),
                            near_extra_id73=sorted(affected))
            else:
                item.update(hits=len(hits),missing_indices=missing,
                            matched_pairs=[dict(pair=list(p),indices=values)
                                           for p,values in joins.items() if len(values)>=3],
                            max_missing_run_mm=round(longest*stride*pitch),
                            near_missing_id73=sorted(affected),
                            matched_angle_deg=round(float(np.median(hits)),2) if hits else None)
        lines.append(item)
    return lines

def review(src,out,dst=None,views=('top','right','left')):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    cloud=src[0].reshape(-1,3)
    centre=(cloud.min(0)+cloud.max(0))/2
    span=np.ptp(cloud[:,0])*1.035
    data={}
    for view in views:
        eye=EYES[view]
        width=1760
        up=View(eye,centre,span).basis[1]
        height=int(np.ceil(2*abs((cloud-centre)@up).max()*width/span))+30
        v=View(eye,centre,span,width,height)
        a=v.read(src)
        b=v.read(dst) if dst is not None else None
        for name,buff,ref in [('obj',a,b),('bsg',b,a)]:
            if buff is None:continue
            image=v.shade(buff)
            draw=ImageDraw.Draw(image)
            lines=project_lines(v,buff,draw,target=ref,reverse=name=='bsg')
            if view=='top':
                lines+=project_lines(v,buff,draw,True,ref,reverse=name=='bsg')
            key=view+'-'+name
            image.save(out/(key+'.png'))
            v.shade(buff,phase=.35).save(out/(key+'-light.png'))
            data[key]=lines
            print(key,len(lines),'tracks',flush=True)
    return data

def crosscheck(lines,checks):
    """Attach geometric evidence to flagged joints. Do not clear a warning on a partial match."""
    pairs={}
    for view,items in lines.items():
        if not view.endswith('-obj'):continue
        for i,item in enumerate(items):
            for row in item.get('matched_pairs',[]):
                key=tuple(row['pair'])
                count=len(row['indices'])
                if key in pairs and pairs[key]['count']>=count:continue
                pairs[key]=dict(view=view,track=i,count=count,kind=item['kind'])
    for check in checks:
        evidence=check['evidence']
        seen=set()
        for row in evidence.get('priority',[]):
            if not isinstance(row,dict) or 'pair' not in row:continue
            key=tuple(sorted(row['pair']))
            if key not in pairs or key in seen:continue
            seen.add(key)
            hit=pairs[key]
            label='凸棱' if hit['kind']=='ridge' else '凹折'
            evidence.setdefault('notes',[]).append(
                f"#{key[0]} 与 #{key[1]} 在 {hit['view']} 第 {hit['track']} 号{label}附近有 {hit['count']} 站同向转角。核对所报位置，保留有依据的折角，单独检查沿线高光。")

def save_report(src,dst,out,obj,save=None,views=('top','right','left')):
    out=Path(out)
    data=review(src,out,dst,views)
    result=dict(obj_sha256=digest(obj),save_sha256=digest(save) if save else None,
                coordinates='author mm, x half-width, y up, z rear',colors=COLORS,tracks=data)
    (out/'tracks.json').write_text(json.dumps(result,ensure_ascii=False,indent=1),encoding='utf8')
    html=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>棱与曲面</title>',
          '<style>body{max-width:1500px;margin:auto;padding:24px;font:16px/1.7 sans-serif;background:#14232f;color:white}a{color:#92e5ed}img{max-width:100%}details{margin-bottom:12px}td{padding-right:20px}</style>',
          '<h1>棱与曲面</h1><p>红线为凸棱，橙线为凹折，青点表示缓弯，紫点表示深度阶差。黑点提示原模上的棱未对上，品红点提示曲面上可能多出一道折角。按原尺寸看图，点击展开定位。<a href="tracks.json">全量数据</a></p>',
          '<p>下表只列连续约 150 mm 及以上的差异。先核对可见性、材质和参考实物。三角化和遮挡均可能误报。不要按点数排名。</p>']
    for key,lines in data.items():
        html.append(f'<h2>{key}</h2><a href="{key}.png"><img src="{key}.png"></a> <a href="{key}-light.png">条光</a>')
        if dst is None:continue
        obj_side=key.endswith("obj")
        field='missing' if obj_side else 'extra'
        html.append('<details><summary>展开连续差异和附近的蒙皮编号</summary><table><tr><th>轨迹号</th><th>类型</th><th>中值角</th><th>最长连续段</th><th>首个疑点 x y z 毫米</th><th>附近 ID73 序号</th></tr>')
        for i,item in enumerate(lines):
            length=item[f'max_{field}_run_mm']
            if length<150:continue
            k=item['missing_indices' if obj_side else 'extra_on_roll_indices'][0]
            pos=item['xyz_mm'][k]
            ids=item[f'near_{field}_id73']
            label='凸棱' if item['kind']=='ridge' else '凹折'
            html.append(f"<tr><td>{i}</td><td>{label}</td><td>{item['angle_deg']}°</td><td>{length} mm</td><td>{pos}</td><td>{ids}</td></tr>")
        html.append('</table></details>')
    (out/'index.html').write_text(''.join(html)+'</html>',encoding='utf8')
    return data

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('obj')
    p.add_argument('out',type=Path)
    p.add_argument('--save',type=Path)
    p.add_argument('--front',required=True)
    p.add_argument('--up',default='+Y')
    p.add_argument('--unit-mm',type=float,default=1000)
    p.add_argument('--scale',type=float)
    p.add_argument('--origin',nargs=3,type=float,default=[0,0,0])
    p.add_argument('--omit')
    p.add_argument('--views',nargs='+',choices=list(EYES),default=list(EYES))
    a=p.parse_args()
    if a.save and not (a.scale and a.scale>0):p.error('Give the original --scale when comparing a save')
    src=source(a.obj,a.front,a.up,a.unit_mm,a.origin,omit=a.omit)
    dst=model(a.save,a.scale) if a.save else None
    save_report(src,dst,a.out,a.obj,a.save,a.views)

if __name__=='__main__':main()
