"""Local styling review of closed road-car BSG shells. Coordinates and ranges in millimetres.
Use the same axes and origin as survey.py. A warning is a place to inspect, not a deletion list.
"""
from pathlib import Path
from html import escape
from collections import Counter
import argparse, hashlib, json, re
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image, ImageDraw
from preview import project, unit
from shape_check import source, model, buf, angle
from audit import audit

DEFAULTS=dict(
    paint=r'body[_ .-]?(colou?r|paint)|car[_ .-]?paint|^paint$|^body$|车漆',
    drl=r'day[\W_]*running|drl|daylight|日行',
    rear=r'tail[\W_]*light(?!s?[_ .-]?(glass|cover))|rear[\W_]*(position|marking)|尾灯',
    tyre=r'tyre|tire|轮胎',
    mirror=r'mirror|后视镜',
)
def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def arr(x):
    return np.asarray(x)
def mids(x):
    return (x.min(0)+x.max(0))/2
def listed(x):
    return list(map(int,np.unique(x[x>=0])))
def role(labels,word):
    for column in (2,0,1):
        matches=np.array([bool(re.search(word,row[column],re.I)) for row in labels])
        if matches.any():return matches
    return matches
def clip(mesh,mask):
    return tuple(m[mask] for m in mesh)
def plate(data):
    tile=Image.fromarray(np.uint8(np.clip(data,0,255)))
    return tile
def board(path,tiles):
    w,h=tiles[0][1].size
    image=Image.new('RGB',(w*2+12,((len(tiles)+1)//2)*(h+27)+4),'#142939')
    d=ImageDraw.Draw(image)
    for i,(name,tile) in enumerate(tiles):
        x=4+(i%2)*(w+4);y=4+(i//2)*(h+27)
        d.text((x+6,y+3),name,fill='#dcf1f2')
        image.paste(tile,(x,y+23))
    image.save(path)
def owners(save):
    blocks=[b for b in ET.parse(save).iter('Block') if b.get('id')=='73']
    sidecar=save.with_suffix('.parts.json')
    names={};saved={}
    if sidecar.is_file():
        doc=json.loads(sidecar.read_text(encoding='utf-8-sig'))
        if doc.get('sha256','').lower()==digest(save):
            saved={i['guid'].lower():i for i in doc.get('index',[])}
    rgb=[];glass=[];paints=[]
    for i,b in enumerate(blocks):
        row=saved.get(b.get('guid').lower(),{})
        names[i]=row.get('name',str(i))
        fields={f.get('key'):f for f in b.find('Data')}
        rgb.append([round(255*float(x.text)) for x in fields['bmt-hue']][:3])
        glass.append(fields['bmt-surfMat'].text=='2')
        paints.append(row.get('paint',''))
    a=arr(rgb);g=arr(glass);p=arr(paints)
    # Infer the main paint for saves without an authoring manifest.
    choices=[tuple(c) for c,t in zip(a,g) if not t and c.max()>=85]
    if not choices:choices=[tuple(c) for c,t in zip(a,g) if not t]
    main=Counter(choices).most_common(1)
    body=(p=='body') if (p=='body').any() else ((a==main[0][0]).all(1)&~g if main else np.zeros(len(a),bool))
    white=(p=='lamp') if (p=='lamp').any() else ((a.min(1)>=190)&(a.max(1)>236)&~g&~body)
    red=(p=='red') if (p=='red').any() else ((a[:,0]>145)&(a[:,0]>1.8*a[:,1])&~g&~body)
    return names,body,white,red,g

class View:
    def __init__(self,eye,centre,span,w=560,h=320):
        self.eye=unit(arr(eye).astype(float))
        self.w=w;self.h=h;self.scale=w/span
        self.basis=project(np.zeros((1,3,3)),self.eye,w,h)[1]
        self.frame=((self.basis@arr(centre))[:2],self.scale)
    def read(self,mesh):
        p=mesh[0]
        # Clip to a world-aligned box on the image plane before rasterization.
        uv=(p@self.basis[:2].T-self.frame[0])*self.scale
        wh=np.array([self.w,self.h])/2+2
        keep=((uv.max(1)>=-wh)&(uv.min(1)<=wh)).all(1)
        if not keep.any():
            shape=(self.h,self.w)
            return np.full(shape,-np.inf),np.zeros(shape+(3,)),np.full(shape,-1,int)
        return buf(clip(mesh,keep),self.eye,self.w,self.h,self.frame)
    def strip(self,n,phase):
        local=n@self.basis.T
        refl=2*local*local[:,2:]-[0,0,1]
        s=refl@unit(arr([.36 if self.eye[2]>=0 else -.36,1.,.16]))
        return (.5+.5*np.cos(12*s+phase))**3
    def shade(self,b,phase=None,mask=None):
        d,n,i=b
        local=n@self.basis.T
        refl=2*local*local[:,:,2:]-[0,0,1]
        if phase is None:
            t=96+107*np.maximum(0,local@unit(arr([-.55,-.85,.52])))+23*local[:,:,2]
            t+=32*np.exp(-((refl[:,:,1]+.62)/.13)**2)
        else:
            t=61+152*self.strip(n.reshape(-1,3),phase).reshape(d.shape)
        color=t[:,:,None]*[.93,1.,1.04]
        if mask is not None:color[mask]=[255,86,37]
        color[i<0]=[177,193,203]
        return plate(color)
    def world(self,b):
        yy,xx=np.indices(b[0].shape)
        q=np.stack([xx-self.w/2,yy-self.h/2],axis=2)/self.scale+self.frame[0]
        return np.dstack([q,np.where(b[2]>=0,b[0],0)])@self.basis

def bounds_by_id(mesh,n):
    xyz,_,ids=mesh
    lo=np.full((n,3),np.inf);hi=-lo.copy()
    np.minimum.at(lo,ids,xyz.min(1));np.maximum.at(hi,ids,xyz.max(1))
    return lo,hi

def rail_strength(norm,valid,gap):
    # Signed transverse slope, rejecting grazing views and missing pixels.
    a=np.rad2deg(np.arctan2(norm[:,:,2],norm[:,:,1]))
    good=valid&(norm[:,:,1]>.63)
    delta=np.roll(a,-gap,0)-np.roll(a,gap,0)
    legal=good&np.roll(good,gap,0)&np.roll(good,-gap,0)
    legal[:gap]=False;legal[-gap:]=False
    return np.where(legal,delta,0)
def trace(field,columns,rows,step):
    """Track the same signed fold through successive cross sections."""
    best=None
    for sign in (-1,1):
        x=field[np.ix_(rows,columns)].T*sign
        local=np.clip(x,0,9)
        dist=abs(rows[:,None]-rows[None,:])
        cost=np.where(dist<=step,dist*1.7/step,1e6)
        score=local[0];prev=[]
        for line in local[1:]:
            cand=score[:,None]-cost
            prev.append(cand.argmax(0))
            score=cand.max(0)+line
        route=[int(score.argmax())]
        for links in reversed(prev):route.append(int(links[route[-1]]))
        chosen=rows[route[::-1]]
        if best is None or score.max()>best[0]:best=(score.max(),sign,chosen)
    return best[1:]
def longest(flags):
    best=run=0
    for f in flags:
        run=run+1 if f else 0
        best=max(best,run)
    return best
def measure_track(s,d,xs,ys,gap,reach):
    sign,track=trace(s,xs,ys,gap)
    expected=sign*s[track,xs]
    choices=track[:,None]+np.arange(-reach,reach+1)
    target=np.maximum(0,sign*d[choices,xs[:,None]]).max(1)
    # A long shallow crease is important even when none of its points exceeds 25 degrees.
    wanted=expected>=1.6
    lost=wanted&(target<np.maximum(1.2,expected*.45))
    enough=wanted.sum()>=len(xs)*.42
    bad=bool(enough and (lost.sum()>=wanted.sum()*.30 or longest(lost)>=4))
    return track,sign,expected,target,wanted,lost,enough,bad

def grow(a,r):
    out=a
    for axis in (0,1):
        b=np.pad(out.astype(int),[(r+1,r) if i==axis else (0,0) for i in range(2)])
        t=np.cumsum(b,axis=axis)
        out=np.diff(np.stack([np.take(t,np.arange(a.shape[axis])+u,axis=axis) for u in (0,2*r+1)]),axis=0)[0]>0
    return out
def fit_mask(m,size=(130,300)):
    y,x=np.nonzero(m)
    if len(x)==0:return np.zeros(size,bool)
    cut=m[y.min():y.max()+1,x.min():x.max()+1]
    return arr(Image.fromarray(cut).resize(size[::-1],Image.Resampling.NEAREST)).astype(bool)
def strokes(mask):
    """Count distinct diagonal runs along the two edges. Diagnostic, not a lamp classifier."""
    if not mask.any():return 0
    y,x=np.where(mask);m=mask[y.min():y.max()+1,x.min():x.max()+1]
    h,w=m.shape
    if h<7:return 0
    step=max(2,round(w*.017))
    count=0
    for a in (m,m[::-1]):
        # Isolate repeated slanted flanks on the upper or lower silhouette.
        curve=a.argmax(0);valid=a.any(0)
        diff=curve[step:]-curve[:-step]
        for sign in (1,-1):
            good=(diff*sign>=.48*step)&(diff*sign<=4.0*step)&valid[step:]&valid[:-step]
            ix=np.flatnonzero(good)
            if not len(ix):continue
            runs=np.split(ix,np.flatnonzero(np.diff(ix)>step)+1)
            n=sum(len(run)>=step and np.ptp(curve[run[0]:run[-1]+step+1])>=.23*h for run in runs)
            count=max(count,int(n))
    return count

def diagonal_ids(ids):
    out=[]
    for i in listed(ids):
        y,x=np.where(ids==i)
        if len(x)<18:continue
        a,v=np.linalg.eigh(np.cov([x,y]))
        slope=np.degrees(np.arctan2(abs(v[1,-1]),abs(v[0,-1])))
        if a[1]>2.25*a[0] and 22<slope<83 and np.sqrt(a[1])>.008*ids.shape[1]:out.append(i)
    return out

def light_metrics(src,dst):
    target=fit_mask(src);made=fit_mask(dst)
    a=(target&grow(made,6)).sum()/max(1,target.sum())
    b=(made&grow(target,6)).sum()/max(1,made.sum())
    return float(a),float(b)


def surface_breaks(src,dst,paint,coat,scale,width,roi,view):
    """Find unsupported joints, even if their visible area is too small for a global percentile."""
    d,n,i=src;e,m,j=dst
    hot=np.zeros_like(i,bool)
    found={}
    k=max(1,round(.008*width*scale))
    # Sample on both sides of the exact visible transition, not all pixels of a panel.
    for axis in (0,1):
        y,x=np.where((j!=np.roll(j,-1,axis))&(j>=0))
        a=(y-k*(axis==0),x-k*(axis==1));b=(y+(k+1)*(axis==0),x+(k+1)*(axis==1))
        ok=roi[y,x]&(a[0]>=0)&(a[1]>=0)&(b[0]<d.shape[0])&(b[1]<d.shape[1])
        y,x=y[ok],x[ok];a=tuple(v[ok] for v in a);b=tuple(v[ok] for v in b)
        u,v=j[a],j[b]
        ref=angle(n[a],n[b]);built=angle(m[a],m[b])
        with np.errstate(invalid='ignore'):
            ok=(u!=v)&(i[a]>=0)&(i[b]>=0)&(u>=0)&(v>=0)&paint[i[a]]&paint[i[b]]
            ok&=coat[u]&coat[v]&(ref<=8)&(built>ref+5)&(built>=8)
            ok&=(abs(d[a]-e[a])<width*.060)&(abs(d[b]-e[b])<width*.060)
            ok&=(abs(d[a]-d[b])<.046*width)&(abs(e[a]-e[b])<.056*width)
        # Compare changes under moving strip light on the very same pair of samples.
        def contrast(field):
            l,r=field[a][ok],field[b][ok]
            return np.max([abs(view.strip(l,p)-view.strip(r,p)) for p in (0,2.1,4.2)],axis=0)
        gain=contrast(m)-contrast(n)
        for l,r,s,t,xx,yy,c in zip(u[ok],v[ok],ref[ok],built[ok],x[ok],y[ok],gain):
            key=tuple(sorted((int(l),int(r))))
            found.setdefault(key,[]).append((s,t,xx,yy,c))
    items=[]
    for ids,vals in found.items():
        pts=np.asarray(vals)[:,2:4]
        length=np.linalg.norm(np.ptp(pts,axis=0))/scale
        if length<width*.017:continue
        a,b,_,_,gain=np.median(vals,axis=0)
        xy=np.asarray(vals)[:,2:4].astype(int)
        dx,dy=np.ptp(xy,axis=0)
        transverse=bool(dy>dx*.7)
        if transverse and gain>.15:hot[xy[:,1],xy[:,0]]=True
        items.append(dict(pair=ids,transverse=transverse,strip_delta=round(float(gain),3),src=round(float(a),1),bsg=round(float(b),1),extent_px_mm=round(length,1)))
    return sorted(items,key=lambda r:-r['extent_px_mm']),hot

def slivers(j,coat,scale,width,roi):
    """Only rank in-frame painted fragments. Measure the exposed shape, including clipped quads."""
    items=[]
    for k in listed(j):
        if not coat[k]:continue
        y,x=np.nonzero(j==k)
        if len(y)<12 or min(y.min(),x.min())<=1 or y.max()>=j.shape[0]-2 or x.max()>=j.shape[1]-2:continue
        pts=np.column_stack([x,y])/scale
        direction=np.linalg.eigh(np.cov(pts.T))[1][:,-1]
        length=np.ptp(pts@direction)
        area=len(y)/(scale*scale)
        if length<=0 or area/length*scale<1.4 or roi[y,x].mean()<.55:continue
        if .055*width<length<.60*width and (length**2/area>7 or area<.004*width**2):
            items.append(dict(id=k,length_mm=round(float(length),1),mean_width_mm=round(float(area/length),1),slim=round(float(length**2/area),1)))
    return sorted(items,key=lambda r:-r['slim'])

class Review:
    def __init__(self,args):
        self.args=args;self.out=Path(args.out)
        self.out.mkdir(parents=True,exist_ok=True)
        self.cfg=json.loads(args.layout.read_text(encoding='utf-8-sig')) if args.layout else {}
        self.src,labels=source(args.obj,args.front,args.up,args.unit_mm,args.origin,True,args.omit)
        self.dst,self.walls=model(args.save,args.scale,with_walls=True)
        self.names,self.body,self.white,self.red,self.glass=owners(args.save)
        if not self.body.any():raise ValueError("No painted surfaces identified")
        self.lo,self.hi=bounds_by_id(self.dst,len(self.names))
        self.mid=(self.hi+self.lo)/2
        self.rules={k:role(labels,self.cfg.get('materials',{}).get(k,pat)) for k,pat in DEFAULTS.items()}
        self.paint=self.rules['paint']
        xyz,_,i=self.src
        tag=self.rules['tyre'][i]
        # Forward +X in game, positive author z towards the tail.
        wheel=xyz[tag].reshape(-1,3)
        self.automatic=False
        p=xyz.reshape(-1,3);self.start=-p[:,0].max();self.length=np.ptp(p[:,0])
        if self.length<1:raise ValueError('Check units')
        if not .65<np.ptp(self.dst[0][:,:,0])/self.length<1.45:
            raise ValueError('Incompatible vehicle lengths. Check orientation, scale and unit-mm.')
        self.height=p[:,1].max();self.ground=p[:,1].min()
        self.h=self.height-self.ground
        self.w=np.max(np.abs(wheel[:,2])) if len(wheel) else np.abs(p[:,2]).max()*.91
        self.rear=self.start+.78*self.length;self.r=self.length*.073
        if len(wheel):
            q=wheel[-wheel[:,0]>self.start+self.length/2]
            if len(q):
                self.automatic=True
                self.rear=-mids(q)[0];self.r=np.ptp(q[:,1])*.5
        self.layout=dict(half_width=float(self.w),rear_z=float(self.rear),rear_radius=float(self.r),height=float(self.h))
        self.layout.update(self.cfg.get('dimensions',{}))
        self.automatic |= {'rear_z','rear_radius','half_width'}<=self.cfg.get('dimensions',{}).keys()
        self.w,self.rear,self.r,self.h=[self.layout[k] for k in ('half_width','rear_z','rear_radius','height')]
        if min(self.w,self.r,self.h)<=0:raise ValueError('Check dimensions')
        self.items=[]
    def record(self,task,side,status,ids,fig,data,text):
        ids=sorted(set(int(i) for i in ids if i>=0))
        self.items.append(dict(task=task,side=side,status=status,panels=ids,names=[self.names[i] for i in ids],image=fig,evidence=data,advice=text))
    def hood(self):
        L=self.length;w=self.w
        a,b=self.cfg.get('hood_z',[self.start+.07*L,self.start+.185*L])
        area=self.cfg.get('hood_x',[.225*w,.49*w])
        if not (0<area[0]<area[1]<.75*w and a<b and (b-a)<L):raise ValueError('Invalid hood search area')
        v=View([0,1,0],[-(a+b)/2,0,0],max(b-a+.1*L,1.12*w),512,768)
        s=v.read(self.src);d=v.read(self.dst)
        gap=max(2,round(.015*w*v.scale))
        ref=rail_strength(s[1],(s[2]>=0)&self.paint[s[2]],gap)
        cur=rail_strength(d[1],(d[2]>=0)&self.body[d[2]],gap)
        xs=np.rint(np.linspace((b-a)*v.scale*.5,-(b-a)*v.scale*.5,23)+v.w/2).astype(int)
        tiles=[v.shade(s),v.shade(d)]
        mark=[ImageDraw.Draw(t) for t in tiles]
        for sign,side in [(1,'R'),(-1,'L')]:
            ys=v.h//2+sign*np.arange(round(area[0]*v.scale),round(area[1]*v.scale))
            if len(ys)<2 or len(set(xs))<12:raise ValueError("Hood search area too small for projection")
            track,pol,exp,got,wanted,lost,enough,bad=measure_track(ref,cur,xs,ys,gap,round(.064*w*v.scale))
            rows=[];ids=[]
            for k,(x,y) in enumerate(zip(xs,track)):
                if not wanted[k]:continue
                owner=int(d[2][y,x])
                rows.append(dict(z=round(float((a+b)/2-(x-v.w/2)/v.scale)),x=round(float((y-v.h/2)/v.scale)),src=round(float(exp[k]),2),bsg=round(float(got[k]),2),lost=bool(lost[k]),id=owner))
                if lost[k]:ids.append(owner)
                for j,p in enumerate(mark):
                    p.ellipse((x-3,y-3,x+3,y+3),fill='#fa4924' if j and lost[k] else '#008471')
            if not rows:enough=False
            # A broad unbroken skin on both sides of an expected crease is direct evidence
            # of over-simplification. Repeated stations also guard against isolated noise.
            blocked=Counter(i for i in ids if i>=0)
            owners=d[2]
            span=max(2,round(.024*w*v.scale))
            bridges=Counter()
            for x,y,missing in zip(xs,track,lost):
                if missing and owners[y,x]>=0 and (owners[y-span:y+span+1,x]==owners[y,x]).all():
                    bridges[int(owners[y,x])]+=1
            cross=[(i,n) for i,n in bridges.most_common() if n>=3]
            info=dict(stations=rows,source_samples=len(rows),lost=int(lost.sum()),longest_run=longest(lost),direction=pol,most_common=blocked.most_common(3),bridges=cross)
            note='跨过原棱线的整片有 '+'、'.join(f'#{i}（{n} 道）' for i,n in cross)+'。' if cross else ''
            self.record('车头主棱',side,'返修' if bad else ('待核' if not enough else '未触发'),ids,'hood.png',info,
                f'有效截面 {len(rows)} 道，弱化或偏离 {int(lost.sum())} 道，最长连续 {longest(lost)} 道。{note}检查机盖主棱、灯角和鼻尖转折。若被宽片跨过，沿实测棱线拆片，分别定两边切面。')
        board(self.out/'hood.png',[('OBJ   /   tracked fold',tiles[0]),('BSG   /   orange = lost or shifted',tiles[1])])
        # Front plane changes have little impact on the outline. Show them at grazing incidence.
        nose=[]
        for label,eye in [('nose',[1,.14,0]),('raking',[1,.50,.65])]:
            cam=View(eye,[-(a+b)/2,self.ground+.45*self.h,0],2.32*w,600,304)
            for title,mesh in [('OBJ',self.src),('BSG',self.dst)]:
                nose.append((title+'   /   '+label,cam.shade(cam.read(mesh),0 if label=='raking' else None)))
        board(self.out/'nose.png',nose)
    def panel_zone(self,sign,side,zone):
        w,r,h,z=self.w,self.r,self.h,self.rear
        rear=zone=='shoulder'
        if rear:
            centre=[.88*w,self.ground+.74*h,z-.13*r]
            eye=[-.48,.57,sign];span=4.65*r
        else:
            centre=[.91*w,self.ground+.47*h,z-1.92*r]
            eye=[.32,.10,sign];span=3.76*r
        x,y,q,a=self.cfg.get(zone,[*centre,span])
        if a<=0:raise ValueError('Check view span')
        v=View(eye,[-q,y,x*sign],a,620,360)
        s=v.read(self.src);d=v.read(self.dst)
        world=v.world(d)
        yz=world[:,:,1]-self.ground
        along=-world[:,:,0]
        if rear:
            roi=(yz>max(.65*h,2.02*r))&(abs(along-q)<.41*a)&(world[:,:,2]*sign>.52*w)
        else:
            roi=(yz>.23*h)&(yz<.66*h)&(abs(along-q)<.27*a)&(world[:,:,2]*sign>.61*w)
        pairs,hot=surface_breaks(s,d,self.paint,self.body,v.scale,w,roi,v)
        bits=slivers(d[2],self.body,v.scale,w,roi)
        if not rear:
            # Wheel openings terminate long arch bands next to the intake.
            bits=[t for t in bits if not (-self.mid[t['id'],0]>z-1.30*r and self.lo[t['id'],1]<self.ground+.21*h)]
        priority=[p for p in pairs if p['transverse'] and p['strip_delta']>.15] if rear else pairs
        ids=[k for p in priority for k in p['pair']]
        source_paint=roi&(s[2]>=0)&self.paint[s[2]]
        on_paint=source_paint&(d[2]>=0)&(~self.body[d[2]])&(~self.glass[d[2]])
        with np.errstate(invalid='ignore'):
            on_paint&=abs(d[0]-s[0])<w*.04
        overlap=Counter(map(int,d[2][on_paint]))
        dark=[(i,n) for i,n in overlap.most_common(5) if n>max(100,.008*source_paint.sum())]
        refspace=int(source_paint.sum())
        ids.extend(i for i,_ in dark)
        warn=grow(hot,1);fig=f'{zone}-{side}.png'
        trial=[]
        if rear:
            # A few short seams at the end of a rail need review, not an automatic rebuild.
            blocked=bool(sum(p['extent_px_mm'] for p in priority)>.16*w or any(p['extent_px_mm']>w*.10 for p in priority))
            uncertain=bool(priority or dark)
            text=f'有 {len(priority)} 对横缝疑似切断亮带，{len(dark)} 件异色片投影落在原模车漆上。沿轮拱到尾灯重新布置长曲边，保留轮眉外缘和真实肩线。检查相位变化时的断带。'
        else:
            suspects={t['id'] for t in bits}
            unsupported=[p for p in pairs if suspects.intersection(p['pair']) and p['strip_delta']>.15]
            blocked=bool(unsupported or (bits and len(pairs)>=3))
            uncertain=bool(bits or pairs or dark)
            text=f'可见细碎片 {len(bits)} 件，另有 {len(pairs)} 对可疑接缝。沿外唇、回折、封底、导流片逐件说明作用。优先试合并三角补丁并把一片封底放在唇后，保留真实导流片。'
            ids.extend(t['id'] for t in bits)
            warn|=np.isin(d[2],[t['id'] for t in bits])
            # In-memory ablation. A deep reveal means the sliver may be covering a gap.
            # A hole calls for rebuilding the surrounding panels, never blind deletion.
            for candidate in bits[:4]:
                i=candidate['id']
                cover=d[2]==i
                alt=v.read(clip(self.dst,self.dst[2]!=i))
                depth=d[0][cover]-alt[0][cover]
                exposed=(~np.isfinite(depth))|(depth>.08*w)
                trial.append(dict(id=i,revealed=round(float(exposed.mean()),3),
                                  near=round(float((abs(depth)<.012*w).mean()),3)))
                probe=v.shade(alt,mask=cover&((alt[2]<0)|(alt[0]<d[0]-.08*w)))
                tiles2=[('BSG   /   #'+str(i),v.shade(d,mask=cover)),
                        ('BSG   /   hidden   /   orange = deep reveal',probe)]
                board(self.out/f'hide-{side}-{i}.png',tiles2)
        valid=bool(refspace>600 and self.automatic) if not self.cfg.get(zone) else refspace>600
        valid=valid and (d[2]>=0).sum()>600
        data=dict(hide=trial,priority=priority,breaks=pairs,thin=bits,other_material_pixels=dark,source_body_px=refspace)
        self.record('后轮上方高光' if rear else '侧进气口碎片',side,'待核' if not valid else ('返修' if blocked else ('待核' if uncertain else '未触发')),ids,fig,data,text)
        marked=v.shade(d,mask=warn)
        mm=arr(marked).copy();mm[on_paint&np.isin(d[2],[i for i,_ in dark])]=[149,68,198]
        tiles=[('OBJ   /   clay',v.shade(s)),('BSG   /   orange: inspect    purple: paint mismatch',Image.fromarray(mm))]
        for ix,phase in enumerate((0,2.1,4.2) if rear else (0,)):
            tiles.extend([(f'OBJ   /   strip {ix+1}',v.shade(s,phase)),(f'BSG   /   strip {ix+1}',v.shade(d,phase))])
        board(self.out/fig,tiles)


    def mirror(self,sign,side):
        w=self.w
        p,_,ids=self.src
        selected=self.rules['mirror'][ids]&(p[:,:,2].mean(1)*sign>w*.68)
        def matching_names(word):
            return np.array([bool(re.search(word,self.names[i],re.I)) for i in range(len(self.names))])
        belongs=self.mid[:,2]*sign>w*.64
        name_match=matching_names('mirror|后视镜')&belongs
        if selected.any():
            centre=mids(p[selected].reshape(-1,3))
        elif name_match.any():
            centre=self.mid[name_match].mean(0)
        else:
            self.record('后视镜',side,'待核',[],None,{},'未找到外后视镜，请核对原模分组与外壳分件名。无外镜时标明不适用。')
            return
        size=self.hi-self.lo
        around=(abs(self.mid-centre)<[.24*w,.19*w,.18*w]).all(1)
        short=(size.max(1)<.405*w)&belongs
        spatial=around&short&(self.mid[:,1]>centre[1]-.13*w)&(self.hi[:,2]*sign>.92*w if sign==1 else self.lo[:,2]*sign>.92*w)
        matches=short&name_match if name_match.any() else spatial
        leg=matching_names('stem|leg|root|stalk|post|mount|arm|支架|镜杆')
        leg|=(self.mid[:,1]<centre[1]-.043*w)&(abs(self.mid[:,2])<abs(centre[2])-.06*w)
        shell=listed(np.flatnonzero(matches&~leg));stem=listed(np.flatnonzero(matches&leg))
        v=View([.78,.22,sign],centre,.59*w,478,310)
        s=v.read(self.src);d=v.read(self.dst)
        fig=f'mirror-{side}.png'
        board(self.out/fig,[('OBJ   /   housing',v.shade(s)),('BSG   /   housing',v.shade(d)),
             ('BSG   /   housing only',v.shade(d,mask=np.isin(d[2],shell))),
             ('BSG   /   support only',v.shade(d,mask=np.isin(d[2],stem)))])
        self.record('后视镜',side,'返修' if len(shell)>1 or len(stem)>1 else ('未触发' if shell else '待核'),
            shell+stem,fig,dict(housing=shell,support=stem),f'镜体 {len(shell)} 件，支架 {len(stem)} 件。先用一片有厚度的弧边蒙皮拟合镜体，支架另计。每侧可试省 {max(len(shell)-1,0)+max(len(stem)-1,0)} 件，优先还给机盖和灯组。')

    def lights(self,sign,side,tail):
        word,what,front=('rear','尾灯',-1) if tail else ('drl','前灯',1)
        p,_,idx=self.src
        # Render light-producing surfaces alone. A conventional opaque lens masks the source signature.
        centres=p.mean(1)
        sel=self.rules[word][idx]&(centres[:,2]*sign>.20*self.w)&((centres[:,0]+self.start+self.length/2)*front>0)
        emitting=(self.red if tail else self.white)
        keep=emitting&(self.mid[:,2]*sign>.20*self.w)&((self.mid[:,0]+self.start+self.length/2)*front>0)
        ids=listed(np.flatnonzero(keep))
        if not sel.any():
            self.record(what,side,'待核',ids,None,{},'未找到独立发光几何。检查材质映射、贴图或参考图，灯罩外轮廓与灯带折点分别取证，禁止自动通过。')
            return
        actual=clip(self.dst,keep[self.dst[2]])
        ref=clip(self.src,sel)
        source_pts=p[sel].reshape(-1,3)
        centre=mids(source_pts)
        span=max(self.w*.40,np.linalg.norm(np.ptp(source_pts,axis=0))*1.35)
        fig=f'{word}-{side}.png'
        tiles=[];metrics=[]
        for label,cam in [('straight',[front,0,0]),('oblique',[front,.62,.52*sign])]:
            v=View(cam,centre,span,500,290)
            a=v.read(ref)[2]>=0;visible=v.read(actual)[2];b=visible>=0
            # Geometry of the source and recreated signature is compared after translation and scale normalization.
            recall,precision=light_metrics(a,b)
            y,x=np.nonzero(a)
            valid=bool(len(x)>25 and min(x.min(),y.min())>0 and x.max()<v.w-1 and y.max()<v.h-1)
            if valid:
                metrics.append(dict(view=label,diagonal_panels=diagonal_ids(visible),source_diagonals=strokes(a),model_diagonals=strokes(b),kept=round(recall,3),supported=round(precision,3),area_ratio=round(float(b.sum()/a.sum()),3)))
            for mask,title in [(a,'OBJ'),(b,'BSG')]:
                plate_rgb=np.full((*mask.shape,3),[32,46,61],dtype=np.uint8)
                plate_rgb[mask]=[255,98,71] if tail else [237,244,251]
                tiles.append((title+'   /   '+label,Image.fromarray(plate_rgb)))
        board(self.out/fig,tiles)
        mismatch=any(x['kept']<.75 or x['supported']<.65 or not .52<x['area_ratio']<1.9 for x in metrics)
        lost=any(min(x['kept'],x['supported'])<.60 or not .40<x['area_ratio']<2.2 for x in metrics)
        # Repeated tilted edges in the reference cannot be replaced with horizontal strips.
        flat=bool(tail and metrics and metrics[0]['view']=='straight' and metrics[0]['source_diagonals']>=3 and not metrics[0]['diagonal_panels'] and metrics[0]['model_diagonals']<metrics[0]['source_diagonals'])
        status='返修' if lost or not ids or flat else ('待核' if len(metrics)<2 or mismatch else '未触发')
        note='分支数、交点、长短臂比例与灯角位置' if not tail else '重复单元数、斜钩与负空间，不能把多组折线并成横杠'
        self.record(what,side,status,ids,fig,dict(views=metrics,flattened=flat),('正投影缺少对应的斜向灯片。' if flat else '')+'独立投影亮带，复查'+note+'。另看装回灯罩后有没有被遮挡。')

    def run(self):
        from facet_review import inspect
        inspect(self,View,board)
        self.hood()
        from flow_review import inspect as inspect_flow
        inspect_flow(self)
        for sign,side in ((1,'R'),(-1,'L')):
            self.panel_zone(sign,side,'vent')
            self.panel_zone(sign,side,'shoulder')
            self.mirror(sign,side)
            self.lights(sign,side,False)
            self.lights(sign,side,True)
        return self.items



def details(e):
    lines=list(e.get("notes",[]))
    if 'stations' in e:
        lost=[a['z'] for a in e['stations'] if a['lost']]
        if lost:lines.append(f'弱化站位从 z = {min(lost)} 至 {max(lost)} mm，逐点见 JSON')
    for t in e.get('thin',[]):
        lines.append(f"#{t['id']}　可见长 {t['length_mm']} mm，平均宽 {t['mean_width_mm']} mm")
    for p in e.get('priority',[])[:6]:
        i,j=p['pair']
        lines.append(f"#{i} / #{j}　原模 {p['src']}° → 存档 {p['bsg']}°　条光反差变化 {p['strip_delta']:+.2f}")
    for a in e.get('views',[]):
        title='正投影' if a['view']=='straight' else '斜投影'
        lines.append(f"{title}　原灯带覆盖 {a['kept']:.0%}　成品落在参考带内 {a['supported']:.0%}　面积比 {a['area_ratio']:.2f}")
    return ''.join('<li>'+escape(x)+'</li>' for x in lines)

def page(out,doc):
    items=doc['checks']
    counts=Counter(x['status'] for x in items)
    title=escape(doc['name'])+'　'+doc['structure']['sha256'][:10]
    header=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>车身造型复核 · {title}</title>
<style>
body{{margin:auto;padding:3vw;max-width:1320px;color:#172d38;background:#edf1f3;font:16px/1.65 system-ui,'Microsoft Yahei',sans-serif}}
section,header{{padding:1.5rem 2rem;background:white;margin:0 0 1.2rem;border-radius:10px}}
h1,h2,h3,p{{margin:0 0 .55rem}} small,summary,li{{color:#465e6b}}summary{{cursor:pointer}}
article{{display:grid;grid-template-columns:2fr 1fr;gap:1.4rem;padding-top:1rem;border-top:1px solid #dce6eb;margin-top:1rem}}
img{{width:100%;display:block}}.tag{{font-size:.88rem;color:#275969;padding:.2em .6em;background:#def0f1;border-radius:5px}}
[data-s=返修]{{color:#932b11;background:#ffede5}}[data-s=待核]{{color:#815608;background:#fff1cc}}
a{{color:#056377;text-decoration:none}}nav a{{margin-right:1.25rem;display:inline-block}}ul{{padding-left:1.2rem}}details{{overflow-wrap:anywhere}}
@media(max-width:850px){{article{{display:block}}img{{margin-bottom:1rem}}section,header{{padding:1rem}}}}
</style><header><small>OBJ　/　BSG 回读　 ·　{title}　 ·　{doc['structure']['parts']} 件</small>
<h1>车身造型复核</h1><p>建议返修 {counts['返修']} 项　待核 {counts['待核']} 项　未触发 {counts['未触发']} 项　 ·　结构检查{'通过' if doc['structural_ok'] else '异常'}，接触组 {doc['structure']['components']} 个</p>
<p>同机位左图为原模，右图为存档。点击图片查看原尺寸。橙色标出疑点，紫色表示车漆位置出现其他材质。R / L 对应作者坐标的正 / 负半宽。编号从第 0 片蒙皮开始。</p>
<p>剪影不参与造型排序。提示只用于定位。先核对选区、真实棱线与遮挡，再决定保留或重铺。未触发仍需查看图片和整车。</p>
<nav>"""
    groups=list(dict.fromkeys(x['task'] for x in items))
    if 'seal' in doc['structure']:
        seal=doc['structure']['seal']
        status='通过' if seal['ok'] else '返修'
        header+=f'<a href="seal/index.html">密封性{status} · {seal["views"]} 机位</a>'
    if doc.get('creases'):
        header+='<a href="creases/index.html">棱与曲面双向对照</a>'
    parts=[header]+[f'<a href="#t{i}">{k}</a>' for i,k in enumerate(groups)]
    parts.append('<a href="review.json">测量数据</a></nav></header>')
    for i,k in enumerate(groups):
        parts.append(f'<section id="t{i}"><h2>{k}</h2>')
        for x in items:
            if x['task']!=k:continue
            fig=x['image'];status=x['status']
            img=f'<a href="{fig}"><img loading="lazy" alt="{k}" src="{fig}"></a>' if fig else '<p>缺少可比的原模分组</p>'
            if fig=='hood.png' and x['side']=='L':img='<p>两侧主棱同在上图。绿色为追踪位置，橙色为同向转折偏弱或偏离。</p>'
            info=' · '.join(f'#{j} {escape(n) if str(j)!=n else ""}' for j,n in zip(x['panels'],x['names']))
            names=f'<details><summary>涉及蒙皮 {len(x["panels"])} 件</summary>{info}</details>' if info else ''
            if k=='车头主棱' and x['side']=='L':
                img='<a href="nose.png"><img alt="前脸与斜光" loading="lazy" src="nose.png"></a>'
            for test in x['evidence'].get('hide',[]):
                path=f"hide-{x['side']}-{test['id']}.png"
                names+=f'''<p><a href="{path}">试隐藏 #{test['id']}</a>　露空或深陷 {test['revealed']:.0%}，近处仍有覆盖 {test['near']:.0%}</p>'''
            parts.append(f"""<article>{img}<div><h3>{x['side']}　<span class="tag" data-s="{status}">{status}</span></h3>
<p>{escape(x['advice'])}</p><ul>{details(x['evidence'])}</ul>{names}</div></article>""")
        parts.append('</section>')
    parts.append('<small>条形光是离线反射模拟。灯组只显示参与比较的发光面，需另查灯罩遮挡、位置与实际游戏效果。</small></html>')
    (out/'index.html').write_text(''.join(parts),encoding='utf-8')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('obj',type=Path)
    p.add_argument('save',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--scale',type=float,required=True)
    p.add_argument('--budget',type=int,required=True)
    p.add_argument('--front',required=True)
    p.add_argument('--up',default='+Y')
    p.add_argument('--unit-mm',type=float,default=1000)
    p.add_argument('--omit')
    p.add_argument('--origin',nargs=3,type=float,default=[0,0,0])
    p.add_argument('--layout',type=Path)
    p.add_argument('--creases',action='store_true',help='Also track signed folds and smooth areas in both directions')
    p.add_argument('--strict',action='store_true')
    a=p.parse_args()
    if not np.isfinite(a.scale) or not a.scale>0:p.error('scale must be positive')
    structure=audit(a.save,a.budget,seal_dir=a.out/'seal' if a.strict else None)
    ok=structure['components']==1 and not structure['normal_suspects'] and structure['parts']<=a.budget
    r=Review(a)
    results=r.run()
    if a.creases:
        from crease_review import save_report, crosscheck
        tracks=save_report(r.src,r.dst,r.out/'creases',a.obj,a.save)
        crosscheck(tracks,results)
    doc=dict(name=a.save.name,source_sha256=digest(a.obj),structure=structure,structural_ok=ok,
             budget=a.budget,scale=a.scale,front=a.front,up=a.up,unit_mm=a.unit_mm,origin=a.origin,
             omit=a.omit,layout=r.layout,overrides=r.cfg,checks=results,creases=a.creases)
    (r.out/'review.json').write_text(json.dumps(doc,indent=2,ensure_ascii=False,allow_nan=False,
                                   default=lambda value:value.item()),encoding='utf-8')
    page(r.out,doc)
    if 'seal' in structure:
        print('车身密封性', '通过' if structure['seal']['ok'] else '返修', r.out/'seal/index.html')
    for t in results:
        print(t['task'],t['side'],t['status'],t['panels'][:10])
    print(r.out/'index.html')
    if a.strict:
        if not ok or not structure['seal']['ok']:return 1
        if any(x['status']!='未触发' for x in results):return 2
    return 0

if __name__=='__main__':
    raise SystemExit(main())
