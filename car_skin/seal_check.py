"""Visual sealing of open-bottom car shells. Inspect the actual ID73 mesh in game axes."""
from html import escape
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image, ImageDraw
from preview import project, raster
from skin import Surface, read_bsg


# Eye directions, not ray directions. No view looks directly up through the allowed floor.
VIEWS = {
    'nose': (1, 0, 0), 'nose-high': (1, .18, 0), 'nose-low': (1, -.12, 0),
    'tail': (-1, 0, 0), 'tail-high': (-1, .18, 0), 'tail-low': (-1, -.12, 0),
    'roof': (0, 1, 0),
}
for side, sign in [('R', 1), ('L', -1)]:
    VIEWS['side-' + side] = (0, 0, sign)
    for end, x in [('nose', 1), ('tail', -1)]:
        VIEWS[end + '-' + side] = (x, .34, .70*sign)
        VIEWS[end + '-low-' + side] = (x, -.10, .56*sign)


def enclosed(empty):
    """4-connected gaps. Union adjacent scanline runs, retaining the exterior as root 0."""
    h, w = empty.shape
    parent = [0]
    spans = []
    previous = []
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = np.diff(np.pad(empty, ((0, 0), (1, 1))), axis=1)
    ys, xs = np.nonzero(edges)
    offsets = np.r_[0, np.bincount(ys, minlength=h).cumsum()]
    for y in range(h):
        current = []
        j = 0
        for lo, hi in xs[offsets[y]:offsets[y+1]].reshape(-1, 2).tolist():
            tag = len(parent)
            parent.append(0 if y in (0, h-1) or lo == 0 or hi == w else tag)
            while j < len(previous) and previous[j][1] <= lo:
                j += 1
            k = j
            while k < len(previous) and previous[k][0] < hi:
                a, b = root(tag), root(previous[k][2])
                parent[max(a, b)] = min(a, b)
                k += 1
            current.append((lo, hi, tag))
            spans.append((y, lo, hi, tag))
        previous = current
    result = np.zeros_like(empty)
    for y, lo, hi, tag in spans:
        if root(tag):
            result[y, lo:hi] = True
    return result


def regions(mask):
    """Group neighbouring observations, including diagonal one-pixel cracks."""
    remaining = set(np.flatnonzero(mask).tolist())
    w = mask.shape[1]
    while remaining:
        group = [remaining.pop()]
        for p in group:
            x = p % w
            for dx in range(-int(x > 0), int(x < w-1)+1):
                for dy in (-w, 0, w):
                    q = p + dx + dy
                    if q in remaining:
                        group.append(q)
                        remaining.remove(q)
        yield np.divmod(np.array(group), w)


def guard(lo, hi):
    """A virtual inner box catches slits connected to the bottom and views of the far wall."""
    # Fractions of the actual machine extent, ordered +X length, Y up, Z width.
    a = lo + (hi-lo)*[.22, .245, .245]
    b = lo + (hi-lo)*[.78, .50, .755]
    vertices = np.where(np.arange(8)[:, None] & [1, 2, 4], b, a)
    faces = []
    for i, j, k in [(1, 2, 4), (2, 4, 1), (4, 1, 2)]:
        for v in [0, i]:
            faces.extend(((v, v+j, v+k), (v+j, v+k, v+j+k)))
    return vertices[faces]


def probe(tri, owners, labels, eye, width, inner, center, minimum):
    # Scale by the longer side so the top view has enough room even for a long car.
    _, basis, _ = project(tri[:1], eye, width, width)
    xy = tri @ basis[:2].T
    span = np.ptp(xy.reshape(-1, 2), axis=0)
    w, h = np.maximum(48, np.ceil(width*span/max(span))).astype(int)
    q, r, frame = project(tri, eye, w, h)
    idx, depth, _ = raster(q, w, h)
    idx, depth = idx.reshape(h, w), depth.reshape(h, w)
    missing = idx < 0
    # Hole on the near half counts even if a wheel or an opposite panel hides the sky.
    full = enclosed(missing)
    near = enclosed(depth < center @ r[2])
    witness = np.zeros_like(full)
    if eye[1] >= 0:
        box = project(inner, eye, w, h, frame)[0]
        _, stop, _ = raster(box, w, h)
        witness = depth < stop.reshape(h, w)
    finding = full | near | witness
    # Classify each ray once. Shading, the black-backing trick and hue never determine a hit.
    ids = np.where(missing, -1, owners[idx])
    values = np.clip(84 + 138*(depth-q[:,:,2].min())/np.ptp(q[:,:,2]), 52, 230)
    rgb = (values[:,:,None]*[.9, .96, 1.]).astype('uint8')
    rgb[missing] = [23, 36, 53]
    issues = []
    for y, x in regions(finding):
        if len(x) < minimum:
            continue
        bounds = [int(x.min()), int(y.min()), int(x.max()), int(y.max())]
        ring = set()
        for dy, dx in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            j, i = (y+dy).clip(0, h-1), (x+dx).clip(0, w-1)
            ring.update(np.unique(ids[j, i][~finding[j, i]]).tolist())
        ring.discard(-1)
        sky = missing[y, x]
        rgb[y, x] = np.where(sky[:, None], [255, 35, 100], [255, 178, 26])
        issues.append(dict(box=bounds, pixels=int(len(x)), background=int(sky.sum()),
                           far=int((~sky).sum()), interior=int(witness[y, x].sum()),
                           neighbors={str(j):labels[j] for j in sorted(ring)}))
    issues.sort(key=lambda i: (-i['pixels'], i['box']))
    image = Image.fromarray(rgb)
    pen = ImageDraw.Draw(image)
    for k, item in enumerate(issues, 1):
        x, y, right, bottom = item['box']
        pen.rectangle((x-3, y-3, right+3, bottom+3), outline='#fd5c76')
        pen.text((x, max(0, y-18)), str(k), fill='white', stroke_width=1, stroke_fill='black')
    return image, dict(eye=eye, size=[int(w), int(h)], pixels_per_block=float(frame[1]),
                       regions=issues)

def inspect_mesh(tri, owners, labels, out, width=1920, minimum=3, views=None):
    """Save the comparison evidence. Pixel counts are per view, not unique physical gaps."""
    if not 128 <= width <= 4096 or minimum < 1:
        raise ValueError('Use 128..4096 pixels and a positive minimum region size')
    tri = np.asarray(tri, dtype=float)
    owners = np.asarray(owners)
    lo, hi = tri.min((0, 1)), tri.max((0, 1))
    if not np.isfinite(tri).all() or np.any(hi <= lo):
        raise ValueError('Need a finite three-dimensional shell')
    inner = guard(lo, hi)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    checks = {}
    for name, eye in (views or VIEWS).items():
        image, checks[name] = probe(tri, owners, labels, eye, width, inner, (lo+hi)/2, minimum)
        image.save(out/(name+'.png'))
    count = sum(len(v['regions']) for v in checks.values())
    return dict(ok=count == 0, flagged_regions=count, width=width, minimum=minimum, views=checks)


def split_seams(specs, removed=()):
    """Compare each unpaired rim with a two-edge path ending on the same pair of nodes."""
    links = {}
    for i, spec in enumerate(specs):
        if i in removed:
            continue
        s = Surface(spec)
        grid = s.machine(s.grid()[0]).astype(float)
        for poly in (grid[0], grid[:, -1], grid[-1, ::-1], grid[::-1, 0]):
            a, b = (tuple(point.round(5)) for point in poly[[0, -1]])
            if a != b:
                links.setdefault((a, b) if a < b else (b, a), []).append((i, poly if a < b else poly[::-1]))
    single = {key:items[0] for key, items in links.items() if len(items)==1}
    graph = {}
    for a,b in single:
        graph.setdefault(a, set()).add(b)
        graph.setdefault(b, set()).add(a)
    def get(a,b):
        if a < b:
            return single[a,b]
        owner, points = single[b,a]
        return owner, points[::-1]
    def distance(p, q):
        v = np.diff(q, axis=0)
        r = p[:,None] - q[:-1]
        t = np.sum(r*v,axis=2)/np.maximum(np.sum(v*v,axis=1),1e-20)
        return np.linalg.norm(r-np.clip(t,0,1)[:,:,None]*v,axis=2).min(1).max()
    for (a,b), (i,p) in single.items():
        d = np.subtract(b,a)
        for m in sorted(graph[a] & graph[b]):
            v = np.subtract(m,a)
            if not 0 < v@d < d@d or np.linalg.norm(np.cross(d,v)) > .12*(d@d):
                continue
            j,q = get(a,m)
            k,r = get(m,b)
            if len({i,j,k}) != 3:
                continue
            chain = np.vstack([q, r[1:]])
            error = max(distance(p,chain),distance(chain,p))
            yield [i,j,k], float(error), np.mean(p,axis=0).tolist()


def check(path, out, sha256, meshes, width=1920, manifest=None):
    """Remove free-standing accessories before projection, never mask image rectangles."""
    path = Path(path)
    meta = Path(manifest) if manifest is not None else path.with_suffix('.parts.json')
    labels = [f'#{i}' for i in range(len(meshes))]
    accessories = {}
    if meta.exists() or manifest is not None:
        data = json.loads(meta.read_text(encoding='utf-8-sig'))
        rows = data.get('index', [])
        gids = [b.get('guid') for b in ET.parse(path).iter('Block') if b.get('id') == '73']
        if data.get('sha256') != sha256 or [row.get('guid') for row in rows] != gids:
            raise ValueError('Stale seal manifest: check SHA256 and ID73 order')
        for i, row in enumerate(rows):
            labels[i] = row.get('name', labels[i])
            group = row.get('group', '').lower().removesuffix('_l').removesuffix('_r')
            if group in ('mirror', 'mirrors', 'spoiler', 'rear_wing'):
                accessories[i] = labels[i]
    keep = [i for i in range(len(meshes)) if i not in accessories]
    if not keep:
        raise ValueError('No shell left after removing accessories')
    owners = np.repeat(keep, [len(meshes[i]) for i in keep])
    result = inspect_mesh(np.vstack([meshes[i] for i in keep]), owners, labels, out, width)
    result.update(sha256=sha256, file=path.name, removed_accessories=accessories)
    # Detect even a subpixel break at a split edge. Free floor edges have no matching path.
    spec = [s for _, s in read_bsg(path)]
    result['split_tolerance_blocks'] = .001
    result['split_edges'] = [
        dict(parts={str(i): labels[i] for i in ids}, middle_game_xyz=pos,
             deviation_blocks=gap, suspect=gap > result['split_tolerance_blocks'])
        for ids, gap, pos in split_seams(spec, accessories)]
    split = sum(row['suspect'] for row in result['split_edges'])
    result['ok'] = result['ok'] and not split
    report = Path(out)/'seal.json'
    report.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    page(Path(out), result)
    flagged = {k:len(v['regions']) for k, v in result['views'].items() if v['regions']}
    return dict(ok=result['ok'], views=len(result['views']), flagged=flagged,
                split_suspects=split, report=str(report))


def page(out, result):
    def names(parts):
        return '、'.join(f'#{i} {escape(name)}' for i, name in parts.items()) or '无'
    views = result['views']
    lines = [f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>车身密封性检查</title><style>
    body{{font:16px/1.65 system-ui,sans-serif;margin:3vw;color:#dce8f1;background:#0e1822}}
    a{{color:#9ad9fb}}small{{color:#aac2d3}}b{{color:#ff9cac}}strong{{color:#ffd375}}
    main{{display:grid;gap:24px;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr))}}
    article{{padding:0 20px 16px;background:#172435}} img{{width:100%}}li{{overflow-wrap:anywhere}}
    </style><header><small>{escape(result['file'])}　/　{result['sha256'][:12]}</small>
    <h1>车身密封性检查</h1>
    <p>{len(views)} 个机位，共标出 {result['flagged_regions']} 处投影疑点。同一缝可能在多张图中出现。
    <a href="seal.json">查看逐处测量</a></p>
    <p><b>粉红</b>表示看到背景。<strong>橙黄</strong>表示看到车内深处或远侧面。点击图片放大，按框号定位邻片。</p>
    <p>本轮投影前移除独立外附件　{names(result['removed_accessories'])}。不向正下方检查整块底板。
    采样不能排除亚像素缝、遮挡和游戏透明材质带来的漏光。</p>
    <h2>一条长边对两条短边</h2><p>实际中面边界的双向采样偏差，单位为格。超过 {result['split_tolerance_blocks']} 格须复查。</p><ul>"""]
    for row in result['split_edges']:
        status = '<b>返修</b>' if row['suspect'] else '通过'
        lines.append(f'<li>{status}　{row["deviation_blocks"]:.7f} 格　{names(row["parts"])}</li>')
    lines.append('</ul></header><main>')
    for name, view in sorted(views.items(), key=lambda item: not item[1]['regions']):
        rows = view['regions']
        lines.append(f'<article><h2>{name}　·　{len(rows)} 处</h2>'
                     f'<a href="{name}.png"><img loading="lazy" src="{name}.png" alt="{name}"></a><ol>')
        for issue in rows:
            lines.append(f'<li>背景 {issue["background"]} 像素，远侧 {issue["far"]} 像素。'
                         f'{names(issue["neighbors"])}</li>')
        lines.append('</ol></article>')
    (out/'index.html').write_text(''.join(lines)+'</main></html>', encoding='utf-8')
