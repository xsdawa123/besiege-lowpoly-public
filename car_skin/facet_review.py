'''Read-back checks for a centre point, closed rear seam and one-piece intake backs.
Measurements in model millimetres, entirely local. The pictures retain the input frame.
'''
import numpy as np
from PIL import Image, ImageDraw
from skin import Surface, read_bsg

def sweep(y, depth, ids, valid, band):
    '''Foremost visible surface in a fixed height band for each lateral position.'''
    accept=valid & (ids>=0) & (y>=band[0]) & (y<=band[1])
    d=np.where(accept,depth,-np.inf)
    row=d.argmax(axis=0)
    col=np.arange(d.shape[1])
    return d[row,col],np.where(accept.any(axis=0),ids[row,col],-1)

def point(profile,owners,radius):
    # Measure both flanks independently. A centre ridge needs some return
    # close to the axis, even if the far station matches perfectly.
    mid=len(profile)//2
    px=np.rint(radius*np.array([0,.0625,.125,.22,.35])).astype(int)
    ids=set()
    sides=[]
    for side in (-1,1):
        at=mid+side*px
        if at.min()<1 or at.max()>=len(profile)-1:return None
        z=np.median(profile[at[:,None]+np.arange(-1,2)],axis=1)
        if not np.isfinite(z).all():return None
        delta=z[0]-z
        sides.append([round(float(d),2) for d in delta])
        ids.update(int(i) for i in owners[mid+side*px[1:3]] if i>=0)
    return dict(flanks=sides,panels=sorted(ids))

def pointed(f,width):
    if not f:return False
    return all(d[1]>.005*width and d[-1]>.024*width and d[1]>.065*d[-1]
               and d[2]>=d[1] and d[3]>=d[2] for d in f['flanks'])

def lost_point(s,d,width,force=False):
    if not (s and d):return None
    if not (force or pointed(s,width)):return False
    if not pointed(d,width):return True
    for a,b in zip(s['flanks'],d['flanks']):
        if b[1]<.55*a[1] or b[2]<.55*a[2] or b[4]<.50*a[4]:return True
    return False

def chart(curves,w):
    out=Image.new('RGB',(620,230),'#172d3a')
    ink=ImageDraw.Draw(out)
    for x in [310,310-35,310+35,114,506]:ink.line((x,27,x,222),fill='#3b5362')
    for k,(x,z,color,title) in enumerate(curves):
        ink.text((14+195*k,6),title,fill=color)
        m=(np.abs(x)<.53*w)&np.isfinite(z)
        if not m.any():continue
        base=np.max(z[m])
        vv=np.where(m)[0]
        for group in np.split(vv,np.where(np.diff(vv)>1)[0]+1):
            if len(group)<2:continue
            ink.line([(310+float(x[i])*560/w,34+float(base-z[i])*900/w) for i in group],fill=color,width=3)
    return out

def front(r,View,board):
    w,h=r.w,r.h
    # All bands share the same lateral field. Keep the spoiler independent.
    bands=r.cfg.get('nose_bands',[[.254,.482],[.273,.309],[.198,.232]])
    if len(bands)!=3 or any(not (0<=lo<hi<=1) for lo,hi in bands):
        raise ValueError('nose_bands requires three increasing height pairs in [0,1]')
    mode=r.cfg.get('nose_style','auto')
    if mode not in ('auto','wedge','soft'):raise ValueError('nose_style must be auto, wedge or soft')
    view=View([1,0,0],[0,r.ground+.5*h,0],1.45*w,800,int(np.ceil(810*h/(1.45*w)))+6)
    traces=[];tiles=[];ids=set()
    for tag,mesh,paint in [('OBJ',r.src,r.paint),('BSG',r.dst,r.body)]:
        b=view.read(mesh)
        d,_,j=b
        y=(view.world(b)[:,:,1]-r.ground)/h
        drawings=[];rows=[]
        for k,(band,color,label) in enumerate(zip(bands,['#ffe49b','#4cddd6','#f88e70'],['Painted nose','Fascia','Lower fold'])):
            valid=(d>-r.start-.14*r.length)
            if k==0:valid&=paint[j]
            z,i=sweep(y,d,j,valid,band)
            px=(np.arange(view.w)-view.w/2)/view.scale
            m=point(z,i,view.scale*w)
            rows.append(m)
            if m and tag=='BSG':ids.update(m['panels'])
            drawings.append((px,z,color,label))
        traces.append(rows)
        tiles.append((tag+'   /   plan profiles, aligned at peak',chart(drawings,w)))
    # A high frontal angle shows both the tip and the lamp -> intake facets.
    for eye,label in [([1,.61,0],'high front'),([1,.36,.53],'lamp to inlet')]:
        v=View(eye,[-r.start-.095*r.length,r.ground+.414*h,0],2.18*w,620,230)
        for tag,mesh in [('OBJ',r.src),('BSG',r.dst)]:
            tiles.append((tag+'   /   '+label,v.shade(v.read(mesh))))
    board(r.out/'prow.png',tiles)
    lost=[];unknown=[];lines=[]
    for k,(label,s,d) in enumerate(zip(['鼻尖','前脸','下折边'],*traces)):
        result=lost_point(s,d,w,mode=='wedge' and k==0)
        if result is None:unknown.append(label)
        elif result and mode!='soft':lost.append(label)
        if s and d:
            def measure(m):
                return ' / '.join(str(round(a[1],1)) for a in m['flanks'])
            lines.append(f"{label}向外 {w/16:.1f} mm 的后收量　原模 {measure(s)} mm → 存档 {measure(d)} mm")
    note='、'.join(lost)+'的尖折变圆或过浅。' if lost else ''
    if unknown:note+='、'.join(unknown)+'取样不足，请核对车漆或高度带。'
    r.record('鼻尖与前脸中折','中线','返修' if lost else '待核' if unknown else '未触发',
             ids,'prow.png',dict(bands=bands,source=traces[0],bsg=traces[1],weak=lost,notes=lines),
             note+'图中三条俯视线各自平移至最前点。沿中折分左右面，再看灯内角、灯下斜面和侧风口拐点是否相接。下折边和最底薄铲分开看。')
def cheeks(r,View,board):
    '''Trace a second, shorter crease ahead of the long hood rails.'''
    from style_review import rail_strength,measure_track
    w=r.w
    a,b=r.cfg.get('cheek_z',[r.start+.031*r.length,r.start+.056*r.length])
    lo,hi=r.cfg.get('cheek_x',[.44*w,.53*w])
    if not (.06*w<lo<hi<.9*w and 0<b-a<r.length*.4):
        raise ValueError('Invalid cheek search area')
    scale=500/max(b-a+.20*w,.42*w)
    gap=max(2,round(.009*w*scale))
    for sign,side in [(1,'R'),(-1,'L')]:
        v=View([0,1,0],[-(a+b)*.5,0,sign*(lo+hi)*.5],500/scale,500,360)
        xs=np.rint(250+np.linspace(.5,-.5,15)*(b-a)*scale).astype(int)
        width=round((hi-lo)*.5*scale)
        reach=max(2,round(.022*w*scale))
        if width+reach>=178 or width<2 or len(set(xs))<10:raise ValueError('Check cheek aspect ratio')
        ys=180+np.arange(-width,width+1)
        src=v.read(r.src);dst=v.read(r.dst)
        fields=[rail_strength(n,(i>=0)&coat[i],gap) for (_,n,i),coat in [(src,r.paint),(dst,r.body)]]
        track,pol,exp,got,wanted,lost,enough,bad=measure_track(*fields,xs,ys,gap,reach)
        tiles=[];fig='cheek-'+side+'.png'
        panels=set();data=[]
        for label,q in [('OBJ',src),('BSG',dst)]:
            im=v.shade(q)
            draw=ImageDraw.Draw(im)
            for k,(x,y) in enumerate(zip(xs,track)):
                if not wanted[k]:continue
                color='#ff5d28' if lost[k] and label=='BSG' else '#008471'
                draw.ellipse((x-3,y-3,x+3,y+3),fill=color)
                if label=='BSG':
                    panels.update(int(i) for i in q[2][y-reach:y+reach+1,x] if i>=0)
                    data.append(dict(z=round((a+b)/2-(x-250)/scale,1),x=round(sign*(lo+hi)/2+(y-180)/scale,1),
                                     src=round(exp[k],1),bsg=round(got[k],1),lost=bool(lost[k])))
            tiles.append((label+'   /   nose to inner lamp corner',im))
        board(r.out/fig,tiles)
        status='返修' if bad else ('未触发' if enough else '待核')
        r.record('灯下斜切面',side,status,panels,fig,dict(stations=data,weak=int(lost.sum()),direction=pol),
                 f'从前沿到灯内角，有效截面 {len(data)} 道，弱化 {int(lost.sum())} 道。核对绿色追踪位置。若原模有窄折面，保留前沿两处不同拐点，不能把内外两条折线接成一条。')

def compare_edges(p,q):
    '''Vertical and fore-aft mismatch over an overlapping horizontal seam.'''
    for a in (p,q):
        if not (np.diff(a[:,2])>0).all():return None
    low=max(p[0,2],q[0,2]);high=min(p[-1,2],q[-1,2])
    if high<=low:return None
    x=np.linspace(low,high,101)
    diff=[np.interp(x,p[:,2],p[:,k])-np.interp(x,q[:,2],q[:,k]) for k in [0,1]]
    return np.hypot(*diff),diff[1],x

def centre_runs(runs,body,w):
    """Return single edges or split left/right arcs with a shared centre vertex."""
    result=[]
    for i,p in runs:
        if p[0,2]>-.21*w:continue
        if p[-1,2]>=.21*w:
            result.append(((i,),p))
            continue
        if abs(p[-1,2])>.001*w:continue
        for j,q in runs:
            if i==j or body[i]!=body[j] or q[-1,2]<.21*w:continue
            if np.linalg.norm(p[-1]-q[0])>.001:continue
            result.append(((i,j),np.vstack([p,q[1:]])))
    return result

def tail(r,edges,View,board):
    w=r.w;end=r.start+r.length
    allowed=~(r.red|r.white|r.glass)
    runs=[]
    for i,ring in enumerate(edges):
        if not allowed[i]:continue
        for p in ring:
            if p[-1,2]<p[0,2]:p=p[::-1]
            if p[0,2]>-.21*w and p[-1,2]<.21*w:continue
            if -p[:,0].mean()<end-.10*r.length:continue
            if not .51<(p[:,1].mean()-r.ground)/r.h<.87:continue
            runs.append((i,p))
    runs=centre_runs(runs,r.body,w)
    candidates=[]
    for i,p in runs:
        if not r.body[i[0]]:continue
        for j,q in runs:
            if r.body[j[0]]:continue
            item=compare_edges(p,q)
            if item is None:continue
            gap,dy,x=item
            if np.median(gap)<.105*w:candidates.append((float(np.median(gap)),i,j,gap,dy,x,p))
    best=min(candidates,key=lambda x:x[0],default=None)
    ids=[];info={};notes=[];status='待核'
    centre=[-end+.04*r.length,r.ground+.70*r.h,0]
    if best:
        _,i,j,gap,dy,x,p=best
        ids=list(i+j);centre=p[np.argmin(abs(p[:,2]))]
        bad=bool(np.mean(dy>.006*w)>.15)
        status='返修' if bad else '待核' if np.max(gap)>.009*w else '未触发'
        info=dict(vertical_mm=round(float(np.max(np.abs(dy))),2),distance_mm=round(float(max(gap)),2),
                  span_mm=[round(float(x[0]),1),round(float(x[-1]),1)])
        notes.append(f"上下边最大高度差 {info['vertical_mm']} mm，空间距离最大 {info['distance_mm']} mm")
    tiles=[]
    for eye,label in [([-1,.035,0],'rear'),([-1,.21,.22],'oblique')]:
        view=View(eye,centre,1.52*w,600,164)
        for tag,mesh in [('OBJ',r.src),('BSG',r.dst)]:
            b=view.read(mesh)
            mask=(b[0]<end-.175*r.length)&(b[2]>=0) if tag=='BSG' else None
            tiles.append((tag+'   /   '+label,view.shade(b,mask=mask)))
    board(r.out/'closure.png',tiles)
    r.record('尾灯上沿接缝','中线',status,ids,'closure.png',dict(**info,notes=notes),
             ('对照车尾横向边界的实际弧线。' if best else '未定位到跨中线的一对边。')+
             '检查中灯两端有无漏光。优先共用一条曲边，内藏式接缝检查遮挡量。橙色为远处表面，距离差不等于可见孔宽。')

def neighbours(a,b,tol):
    # Shared end points are enough for marking a possible cap, even with
    # independent 71/72 blocks. A mere shared vertex is not a whole seam.
    for p in a:
        if np.linalg.norm(p[0]-p[-1])<tol*3:continue
        for q in b:
            if any(np.linalg.norm(p[[0,-1]]-v,axis=1).max()<tol for v in [q[[0,-1]],q[[-1,0]]]):return True
    return False

def split_runs(mask):
    '''A protrusion or cut through a single back can split its visible outline.'''
    def parallel(m):
        s=np.cumsum(m,axis=1)
        hole=(~m)&(s>=2)&(s[:,-1:]-s>=2)
        lines=np.flatnonzero(hole.sum(1)>=2)
        groups=np.split(lines,np.flatnonzero(np.diff(lines)>1)+1)
        return max(map(len,groups))
    return max(parallel(mask),parallel(mask.T))

def backing(r,edges,sign,side,View,board):
    w,h=r.w,r.h
    x,y,z,span=r.cfg.get('vent',[.91*w,r.ground+.47*h,r.rear-1.92*r.r,3.76*r.r])
    size=r.hi-r.lo
    pool=np.flatnonzero((~(r.body|r.red|r.white|r.glass))&
        (np.abs(-r.mid[:,0]-z)<span*.32)&(np.abs(r.mid[:,1]-y)<.25*h)&
        (r.mid[:,2]*sign>.60*w)&(size[:,0]<.61*span)&(size[:,2]>.052*w))
    # A back is tall and extends into the shell. This excludes rocker skirts.
    bases=[int(i) for i in pool if size[i,1]>.165*h and size[i,2]>.09*w]
    ids=set(bases)
    for i in bases:
        for j in pool:
            if i!=j and neighbours(edges[i],edges[j],w*.002):ids.add(int(j))
    tiles=[];vis=set();interruptions=[]
    for eye,label in [([.63,.04,sign],'opening'),([1,-.19,.69*sign],'under the lip')]:
        v=View(eye,[-z,y,x*sign],span*.71,460,300)
        a=v.read(r.src);b=v.read(r.dst)
        mask=np.isin(b[2],list(ids))
        interruptions.append(split_runs(mask))
        vis.update(int(i) for i in np.unique(b[2][mask]))
        im=v.shade(b)
        palette=['#42c7ca','#fd7149','#f5af36','#b672cd']
        pixels=np.array(im)
        for k,i in enumerate(sorted(ids)):
            rgb=bytes.fromhex(palette[min(k,3)][1:])
            selected=b[2]==i
            pixels[selected]=pixels[selected]*.24+np.array(list(rgb))*.76
        tiles.extend([('OBJ   /   '+label,v.shade(a)),('BSG   /   one colour per panel',Image.fromarray(pixels))])
    fig='back-'+side+'.png'
    board(r.out/fig,tiles)
    status='返修' if len(vis)>1 else '待核' if not vis or len(ids)>1 or max(interruptions)>=4 else '未触发'
    note=f'候选封板 {len(ids)} 片，两视角可见 {len(vis)} 片。'
    if max(interruptions)>=4:note+='投影内出现分叉，请看上沿是否穿出、漏光或被真实叶片遮挡。'
    r.record('进气口单片封底',side,status,ids,fig,dict(candidates=sorted(ids),visible=sorted(vis),interrupted_rows=interruptions),
        note+'一个连续暗腔先试一块弧边四边面。拐点多时把边埋进唇后，保留回折深度。勿补暗色小三角。未命中、独立导流片和多腔需人工复核。')

def inspect(r,View,board):
    edges=[[e(np.linspace(0,1,49)).astype(float)*(1000/r.args.scale)
            for e in Surface(s).edges] for _,s in read_bsg(r.args.save)]
    front(r,View,board)
    tail(r,edges,View,board)
    cheeks(r,View,board)
    for sign,side in [(1,'R'),(-1,'L')]:
        backing(r,edges,sign,side,View,board)
