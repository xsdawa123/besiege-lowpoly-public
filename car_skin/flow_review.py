"""Inspect continuous painted surfaces in the exported file against the same OBJ."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import ImageDraw
from shape_check import angle
from style_review import Review, View, board, digest


def position(view,b,yy,xx):
    """Observed author-space sample nearest to the centre of the flagged pixels."""
    uv=np.column_stack([xx-view.w/2,yy-view.h/2])/view.scale+view.frame[0]
    xyz=(np.c_[uv,b[0][yy,xx]]@view.basis)[:,[2,1,0]]*[1,1,-1]
    k=np.linalg.norm(xyz-np.median(xyz,axis=0),axis=1).argmin()
    return np.round(xyz[k],1).tolist()

def scan(a, b, paint, body, region, half_width, view, walls=None):
    """Compare normal changes across seams of any orientation and inside large faces."""
    z, n, i = a
    d, m, j = b
    size = view.scale * half_width
    valid = (i >= 0) & (j >= 0) & paint[i] & body[j] & region
    with np.errstate(invalid='ignore'):
        valid &= abs(z - d) < .065 * half_width
    hot = np.zeros(i.shape, bool)
    records = {}
    for axis in (0, 1):
        k = max(2, round(.007 * size))
        edge = (j != np.roll(j, -1, axis))
        # Dense sampling on joins and a coarser scan for buckles inside patches.
        row, col = np.indices(i.shape)
        y, x = np.where(valid & (edge | ((row % 3 == 0) & (col % 3 == 0))))
        l = (y - k * (axis == 0), x - k * (axis == 1))
        r = (y + (k+1) * (axis == 0), x + (k+1) * (axis == 1))
        cut = (l[0] >= 0) & (l[1] >= 0) & (r[0] < i.shape[0]) & (r[1] < i.shape[1])
        y, x = y[cut], x[cut]
        l, r = tuple(t[cut] for t in l), tuple(t[cut] for t in r)
        good = valid[l] & valid[r]
        with np.errstate(invalid='ignore'):
            good &= (abs(z[l]-z[r]) < .045*half_width) & (abs(d[l]-d[r]) < .045*half_width)
        ref, dst = angle(n[l], n[r]), angle(m[l], m[r])
        cross = j[l] != j[r]
        # Do not mistake a source crease for a defect. Never require a vertical seam.
        bad = good & (ref < 8) & (dst-ref > np.where(cross, 7, 12)) & (dst > np.where(cross, 9, 15))
        bad &= ~cross | edge[y, x]
        def contrast(norm):
            return np.max([abs(view.strip(norm[l][bad], t)-view.strip(norm[r][bad], t))
                           for t in (0., 2.094, 4.189)], axis=0)
        delta = contrast(m) - contrast(n)
        rim=np.zeros(len(y),bool) if walls is None else (walls[l]|walls[r])
        for u, v, yy, xx, src, val, gain, sidewall in zip(j[l][bad], j[r][bad], y[bad], x[bad],
                                              ref[bad], dst[bad], delta,rim[bad]):
            key = tuple(sorted((int(u), int(v))))
            records.setdefault(key, []).append((yy, xx, src, val, gain, sidewall))
    rows = []
    for ids, pts in records.items():
        pts = np.unique(np.asarray(pts), axis=0)
        length = np.linalg.norm(np.ptp(pts[:, :2], axis=0))/view.scale
        if len(pts) < 4 or length < .016*half_width:
            continue
        yy, xx = pts[:, :2].astype(int).T
        hot[yy, xx] = True
        s, t, delta = np.median(pts[:, 2:5], axis=0)
        rim_only = ids[0]==ids[1] and pts[:,5].all()
        rows.append(dict(pair=ids, src=round(float(s), 1), bsg=round(float(t), 1),
                         xyz_mm=position(view,b,yy,xx),
                         extent_mm=round(float(length), 1), samples=len(pts),
                         strip_delta=round(float(delta), 3),
                         kind='joint' if ids[0]!=ids[1] else ('rim' if rim_only else 'buckle')))
    return sorted(rows, key=lambda p: -p['samples']), hot, int(valid.sum())


def reversal(a,b,paint,body,region,half_width,view):
    """Find normal direction reversals at broader scale, across otherwise smooth seams."""
    z,n,i=a
    d,m,j=b
    valid=(i>=0)&(j>=0)&paint[i]&body[j]&region
    with np.errstate(invalid='ignore'):
        valid &= abs(z-d)<.065*half_width
    k=max(3,round(view.scale*.08*half_width))
    hot=np.zeros(i.shape,bool)
    samples={}
    for axis in (0,1):
        y,x=np.where(valid)
        h,w=i.shape
        dy,dx=k*(axis==0),k*(axis==1)
        inside=(y>=dy)&(y<h-dy)&(x>=dx)&(x<w-dx)
        y,x=y[inside],x[inside]
        l,c,r=(y-dy,x-dx),(y,x),(y+dy,x+dx)
        good=valid[l]&valid[r]&valid[(y-dy//2,x-dx//2)]&valid[(y+dy//2,x+dx//2)]
        with np.errstate(invalid='ignore'):
            for data in [z,d]:
                good&=(abs(data[l]-data[c])<.092*half_width)&(abs(data[r]-data[c])<.092*half_width)
        def turn(t):
            return angle(t[l],t[c])+angle(t[c],t[r])-angle(t[l],t[r])
        src,dst=turn(n),turn(m)
        bad=good&(src<4.)&(dst>12.)&(dst-src>10.)&(angle(n[l],n[r])<28)&(dst<75.)
        # Ignore isolated pixels along flags, glass edges or small chrome trim.
        density=np.zeros(i.shape,np.int32)
        density[y[bad],x[bad]]=1
        sums=np.pad(density,((3,2),(3,2))).cumsum(0).cumsum(1)
        count=sums[5:,5:]+sums[:-5,:-5]-sums[:-5,5:]-sums[5:,:-5]
        bad &= count[c]>=18
        p=j[c][bad]
        for key in np.unique(p):
            take=bad&(j[c]==key)
            if take.sum()<20:continue
            hot[y[take],x[take]]=True
            samples.setdefault(int(key),[]).extend(zip(src[take],dst[take]))
    rows=[]
    for key,values in samples.items():
        s,t=np.median(values,axis=0)
        rows.append(dict(panel=key, samples=len(values),src=round(float(s),1),bsg=round(float(t),1),
                         xyz_mm=position(view,b,*np.where(hot&(j==key)))))
    return rows,hot


def zones(r):
    cfg = r.cfg.get('flow_zones')
    if cfg is None:
        cfg = [dict(name='后窗下角及尾肩', box=[.46*r.w, .97*r.w, r.ground+.617*r.h,
                 r.ground+.91*r.h, r.rear-.81*r.r, r.rear+2.64*r.r])]
    if not isinstance(cfg, list) or not cfg:
        raise ValueError('flow_zones requires at least one inspection area')
    for item in cfg:
        limits = np.asarray(item['box'], float).reshape(3, 2)
        if not np.isfinite(limits).all() or np.any(limits[:, 0] >= limits[:, 1]) or limits[0, 0] < 0:
            raise ValueError('Expected increasing |x|, y and z intervals in author mm')
        yield str(item['name']), limits


def inspect(r):
    for idx, (title, limits) in enumerate(zones(r)):
        x, y, z = np.mean(limits, axis=1)
        span = 1.32 * max(np.ptp(limits, axis=1)*[1, 1.7, 1])
        for side, sign in [('R', 1), ('L', -1)]:
            turns=[]
            tiles, evidence, ids, coverage = [], [], set(), []
            for label, eye in [('rear', [-1, .40, sign*1.08]), ('high', [-.75, 1.1, sign*.68])]:
                v = View(eye, [-z, y, sign*x], span, 620, 348)
                a = v.read(r.src)
                # Rasterize the wall flag together with the owner. Keep every flagged
                # pixel, and distinguish a thickness edge from a folded panel interior.
                p,n,i=r.dst
                d,m,packed=v.read((p,n,2*i+getattr(r,'walls',0)))
                b=d,m,packed//2
                walls=(packed>=0)&(packed%2==1)
                world = v.world(b)[:, :, [2, 1, 0]]*[sign, 1, -1]
                mask = ((world >= limits[:, 0]) & (world <= limits[:, 1])).all(-1)
                rows, hot, count = scan(a, b, r.paint, r.body, mask, r.w, v, walls)
                bends, amber=reversal(a, b, r.paint, r.body, mask, r.w, v)
                for bend in bends:
                    bend['camera']=label
                    ids.add(bend['panel'])
                turns.extend(bends)
                coverage.append(count)
                for p in rows:
                    p['camera'] = label
                    ids.update(p['pair'])
                evidence.extend(rows)
                marked = v.shade(b)
                draw = ImageDraw.Draw(marked)
                for yy, xx in np.argwhere(amber):
                    draw.ellipse((xx-1, yy-1, xx+1, yy+1), fill='#ffb21a')
                for yy, xx in np.argwhere(hot):
                    draw.ellipse((xx-1, yy-1, xx+1, yy+1), fill='#f45429')
                tiles.extend([('OBJ / '+label, v.shade(a)), ('BSG / '+label+' / inspect', marked)])
                phases = [0, 2.094, 4.189] if label=='rear' else [1.05]
                for k, phase in enumerate(phases):
                    tiles.extend([('OBJ / light '+str(k+1), v.shade(a, phase)),
                                  ('BSG / light '+str(k+1), v.shade(b, phase))])
            image = 'flow-%d-%s.png' % (idx, side)
            board(r.out / image, tiles)
            pairs = sorted(set(tuple(p['pair']) for p in evidence if p['kind']!='rim'))
            rims = sorted(set(p['pair'][0] for p in evidence if p['kind']=='rim'))
            status = '返修' if pairs or turns else '待核' if rims or min(coverage) < 1000 else '未触发'
            notes = [f'两视角有效像素 {coverage}，突折组合 {len(pairs)} 组，反弯涉及 {len(set(p["panel"] for p in turns))} 张面。']
            for u, w in pairs:
                notes.append(f'#{u} {r.names[u]}　#{w} {r.names[w]}')
            for u in rims:
                notes.append(f'#{u} {r.names[u]} 仅采到加厚侧壁与面片的转角，核对露边和缝隙。')
            for turn in turns:
                idx_panel=turn["panel"]
                notes.append(f'反弯 #{idx_panel} {r.names[idx_panel]} {turn["camera"]}，位置 {turn["xyz_mm"]} mm，转角余量 {turn["src"]}° → {turn["bsg"]}°')
            r.record(title, side, status, ids, image,
                     dict(priority=evidence, reversals=turns, notes=notes, box=limits.tolist(), samples=coverage),
                     '橙色标出原模近乎平顺而存档突折的区域。同号表示面内扭折。黄色为更大范围内的额外反弯。检查条光有无夹尖、反弯及横断。先重排大面和端点，再调弧高。')


    from shoulder_review import inspect as inspect_shoulder
    inspect_shoulder(r)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['obj','save','out']:
        p.add_argument(name, type=Path)
    p.add_argument('--front', required=True)
    p.add_argument('--up', default='+Y')
    p.add_argument('--origin', nargs=3, type=float, default=[0,0,0])
    p.add_argument('--scale', type=float, required=True)
    p.add_argument('--unit-mm', type=float, default=1000)
    p.add_argument('--layout', type=Path)
    p.add_argument('--omit')
    p.add_argument('--strict', action='store_true')
    a = p.parse_args()
    r = Review(a)
    inspect(r)
    doc = dict(sha256=digest(a.save), source_sha256=digest(a.obj), checks=r.items)
    (r.out / 'flow.json').write_text(json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')
    for row in r.items:
        print(row['task'],row['side'],row['status'],*row['evidence']['notes'])
    return 2 if a.strict and any(x['status']!='未触发' for x in r.items) else 0


if __name__ == '__main__':
    raise SystemExit(main())
