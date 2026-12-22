"""Look for a continuous convex shoulder in the source, then inspect both flanks."""
import numpy as np
from PIL import ImageDraw
from shape_check import angle
from style_review import View, board, longest, trace


def field(buf, mask, sign, k, width):
    """Signed outward turn across the shoulder, rejecting holes and depth steps."""
    depth,n,ids=buf
    tilt=np.degrees(np.arctan2(sign*n[...,2],n[...,1]))
    valid=(ids>=0)&mask[ids]&(tilt>-12)&(tilt<83)
    def up(a):return np.roll(a,k,axis=0)
    def down(a):return np.roll(a,-k,axis=0)
    ok=valid&up(valid)&down(valid)&(up(tilt)<46)&(down(tilt)>24)
    ok[:k]=False
    ok[-k:]=False
    with np.errstate(invalid='ignore'):
        ok &= (abs(up(depth)-depth)<.025*width)&(abs(down(depth)-depth)<.025*width)
    return np.where(ok,np.maximum(0,down(tilt)-up(tilt)),0.)


def follow(src,dst,xs,rows,step,reach):
    """Trace source first. A strong isolated detail cannot fill a long missing run."""
    # Prefer sustained runs over a single intense intake edge.
    _,ref=trace(src*.55,xs,rows,step)
    target=src[ref,xs]
    offsets=np.arange(-reach,reach+1)
    yy=ref[:,None]+offsets
    strength=dst[yy,xs[:,None]]
    merit=np.minimum(strength,32)-abs(offsets)*4./reach
    route=ref+offsets[merit.argmax(1)]
    actual=dst[route,xs]
    need=target>=9
    found=actual>=np.clip(target*.45,8,19)
    return ref,route,target,actual,need,found


def check(need,found,valid,aligned,jumps):
    if not aligned or valid.mean()<.72:
        return '待核'
    if need.mean()<.55 or longest(need)<7:
        return '待核'
    lost=need&~found
    if lost.sum()>=need.sum()*.22 or longest(lost)>=4 or jumps:
        return '返修'
    return '未触发'


def guide(samples):
    """Three anchor points and two intervening arc points, never one part per sample."""
    p=np.asarray(samples)
    if len(p)<7 or np.ptp(p[:,2])<=0:return None
    t=(p[:,2]-p[0,2])/np.ptp(p[:,2])
    q=np.linspace(0,1,5)
    xyz=np.polynomial.polynomial.polyval(q,np.polynomial.polynomial.polyfit(t,p,2)).T
    return dict(anchors=xyz[::2].round(1).tolist(),mids=xyz[1::2].round(1).tolist())


def inspect(r):
    w=r.w
    a,b=r.cfg.get('ridge_z',[r.rear-1.68*r.r,r.rear+1.60*r.r])
    x0,x1=r.cfg.get('ridge_x',[.78*w,1.01*w])
    y0,y1=r.cfg.get('ridge_y',[r.ground+.57*r.h,r.ground+.86*r.h])
    if not (0<x0<x1 and y0<y1 and .45*w<b-a<4*w):
        raise ValueError('Check ridge_x, ridge_y and ridge_z in author mm')
    for sign,side in [(1,'R'),(-1,'L')]:
        span=max(1.15*(b-a),1.4*w)
        v=View([0,1,sign],[-(a+b)/2,(y0+y1)/2,sign*(x0+x1)/2],span,840,380)
        s,d=v.read(r.src),v.read(r.dst)
        xyz=v.world(s)[:,:,[2,1,0]]*[sign,1,-1]
        region=((xyz[...,0]>=x0)&(xyz[...,0]<=x1)&(xyz[...,1]>=y0)&(xyz[...,1]<=y1))
        size=v.scale*w
        k=max(2,round(.009*size))
        reach=round(.035*size)
        stride=round(.055*size)
        margin=reach+stride+k+1
        xs=np.rint(v.w/2+sign*np.linspace(b-a,a-b,35)*v.scale*.5).astype(int)
        rows=np.arange(margin,v.h-margin)
        f=field(s,r.paint,sign,k,w)*region
        g=field(d,r.body,sign,k,w)
        ref,route,target,actual,need,found=follow(f,g,xs,rows,max(4,round(.012*size)),reach)
        with np.errstate(invalid='ignore'):
            aligned=abs(s[0][ref,xs]-d[0][route,xs])<.055*w
        found &= aligned
        ok=region&(s[2]>=0)&r.paint[s[2]]
        visible=ok[:,xs].sum(0)>=k*3
        images=[v.shade(s),v.shade(d)]
        marks=[ImageDraw.Draw(tile) for tile in images]
        jumps=[]
        flank_counts=[]
        ids=set()
        for dy in [-stride,stride]:
            p,q=ref+dy,route+dy
            valid=need&found
            for buf,mask,y in [(s,r.paint,p),(d,r.body,q)]:
                lab=buf[2][y,xs]
                valid &= (lab>=0)&mask[lab]
            flank_counts.append(int((valid[1:]&valid[:-1]).sum()))
            def along(buf,y):
                n=buf[1][y,xs]
                return angle(n[1:],n[:-1])
            u,t=along(s,p),along(d,q)
            hit=(valid[1:]&valid[:-1]&(u<7)&(t-u>9)&(t>12))
            for i in np.flatnonzero(hit):
                pair=[int(d[2][q[j],xs[j]]) for j in (i,i+1)]
                ids.update(pair)
                jumps.append(dict(inside=dy<0,z_mm=round(float(xyz[ref[i],xs[i],2])),
                                  src=round(float(u[i]),1),bsg=round(float(t[i]),1),pair=pair))
                marks[1].line([(xs[j],q[j]) for j in (i,i+1)],fill='#e03152',width=5)
        for i in np.flatnonzero(need):
            x=xs[i]
            for j,y in enumerate((ref[i],route[i] if found[i] else ref[i])):
                col='#00b7ab' if j==0 or found[i] else '#ff501d'
                marks[j].ellipse((x-3,y-3,x+3,y+3),fill=col)
            ids.update(d[2][route[i]-k:route[i]+k+1,x].tolist())
        filename='ridge-'+side+'.png'
        tiles=[('OBJ / convex shoulder',images[0]),('BSG / orange = lost, red = jump',images[1])]
        for phase in (0.,2.094):
            tiles.extend([('OBJ / strip',v.shade(s,phase)),('BSG / strip',v.shade(d,phase))])
        board(r.out/filename,tiles)
        samples=xyz[ref[need],xs[need]].round(1)
        status=check(need,found,visible,r.automatic,jumps)
        matched=int((need&found).sum())
        if status=='未触发' and min(flank_counts)<max(4,matched*.4):
            status='待核'
        run=int(longest(need&~found))
        notes=[f'后肩主棱匹配 {matched}/{int(need.sum())} 站，最长连续缺失 {run} 站，两侧沿线异常 {len(jumps)} 处。']
        if status=='待核':
            notes.append('先核对轮位、材质与选区。若原模为圆肩，请用条光图检查，勿强造棱。')
        plan=guide(samples) if status!='待核' else None
        data=dict(notes=notes,reference_mm=samples.tolist(),guide_mm=plan,jumps=jumps,flank_intervals=flank_counts,
                  matched=matched,expected=int(need.sum()),longest_missing=run,
                  stations_mm=xyz[ref,xs,2].round(1).tolist(),
                  missing_mm=xyz[ref[need&~found],xs[need&~found],2].round(1).tolist(),
                  src_deg=target.round(1).tolist(),bsg_deg=actual.round(1).tolist())
        r.record('后轮上方主棱与两侧高光',side,status,ids,filename,data,
                 '沿同一条原模棱排两排长面。先对准棱，再分别修顺内外两排。橙点为缺棱，红段为沿线法线突变。仍需看斜后方条光图。')
