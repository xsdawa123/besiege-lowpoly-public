"""Car shell authoring helpers. Coordinates in game units, forward -Z, up +Y."""
import collections
import colorsys
import hashlib
from pathlib import Path
import sys
import tempfile
import uuid
import xml.etree.ElementTree as ET
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from hybridfit.surface import Surface, Spec, read_bsg

PALETTE = {
    'tyre': (31,32,37), 'carbon': (29,32,39), 'black': (18,21,25),
    'void': (9,12,15), 'satin': (51,56,61), 'aqua': (1,211,191),
    'petrol': (0,145,141), 'ice': (172,202,205), 'body': (188,197,200),
    'silver': (225,229,228), 'rim': (86,92,99), 'metal': (110,120,131),
    'glass': (62,94,102), 'red': (247,39,32), 'lime': (231,248,42),
    'lamp': (251,252,244), 'trim': (40,45,51), 'graphite': (45,54,65),
    'white': (200,207,210), 'lens': (114,143,164), 'shadow': (16,19,24),
    'livery': (36,44,54), 'backing': (0,0,0)
}

def rotated(a):
    return np.asarray(a, float)[..., [2,1,0]] * [-1.,1.,1.]

def fmt(x):
    if not np.isfinite(float(x)):
        raise ValueError('Non-finite coordinate')
    if x==1.e-6:
        return '0.000001'
    return format(float(x), '.14g')

def vector(parent, tag, xyz):
    ET.SubElement(parent, tag, **dict(zip('xyzw', map(fmt, xyz))))

def field(el, tag, key, value=None):
    node = ET.SubElement(el, tag, key=key)
    if value is not None:
        node.text = str(value)
    return node

def document(parts, name, budget, palette, core):
    if not parts or len(parts)+1 > budget:
        raise ValueError(f'{len(parts)+1} parts including core, budget {budget}')
    paints = {**PALETTE, **(palette or {})}
    root = ET.Element('Machine', name=name, version='1', bsgVersion='1.4')
    base = ET.SubElement(root, 'Global')
    vector(base, 'Position', (0,1.5,0))
    vector(base, 'Rotation', (0,0,0,1))
    field(ET.SubElement(root,'Data'), 'StringArray', 'requiredMods')
    blocks = ET.SubElement(root, 'Blocks')
    def add(i, tag, position, scale=1):
        gid = str(uuid.uuid5(uuid.NAMESPACE_URL, f'car/{name}/{i}/{tag}'))
        block = ET.SubElement(blocks, 'Block', id=str(i), guid=gid)
        t = ET.SubElement(block, 'Transform')
        vector(t, 'Position', position)
        vector(t, 'Rotation', (0,0,0,1))
        vector(t, 'Scale', [scale]*3)
        return gid, ET.SubElement(block, 'Data')

    _, data = add(0, 'core', rotated(core), .175)
    field(data,'Integer','bmt-version',0)
    field(data,'String','bmt-TransformHolder')
    nodes, edges, owners, expected = {}, {}, collections.Counter(), {}
    key = lambda u: tuple(np.round(u, 7))
    for k, (group, mat, v, c, thickness) in parts.items():
        v = rotated(v)
        if v.shape not in ((3,3),(4,3)) or not 0 < thickness <= 10:
            raise ValueError(f'{k}: invalid corners or thickness')
        c = (v+np.roll(v,-1,axis=0))/2 if c is None else rotated(c)
        if c.shape != v.shape or len(set(map(key,v))) != len(v):
            raise ValueError(f'{k}: check control count or coincident corners')
        if not np.isfinite(v).all() or not np.isfinite(c).all():
            raise ValueError(f'{k}: non-finite vertex')
        ids, ring = [], []
        for a in v:
            if key(a) not in nodes:
                nodes[key(a)] = add(71, len(nodes), a)[0]
            ids.append(nodes[key(a)])
        for j, center in enumerate(c):
            a, b = ids[j], ids[(j+1)%len(ids)]
            e = (frozenset((a,b)),key(center))
            if e not in edges:
                edges[e], d = add(72, len(edges), center)
                field(d,'String','bmt-TransformHolder')
                field(d,'String','start',a)
                field(d,'String','end',b)
            owners[e] += 1
            if owners[e] > 2:
                raise ValueError(f'{k}: three skins share edge {j}, give the fin its own rim')
            ring.append(edges[e])
        # The tiny scale belongs to the new backing skin only. Nodes and
        # curved-edge points remain in full machine coordinates.
        scale=1.e-6 if mat=='backing' else .1
        gid, d = add(73, k, v[0], scale)
        expected[gid] = (k, Spec(v,c,pos=v[0],scale=(scale,)*3,thickness=thickness))
        rgb = np.asarray((0,0,0) if mat=='backing' else paints[mat], float)/255
        if rgb.shape!=(3,) or not np.all((rgb>=0)&(rgb<=1)):
            raise ValueError(f'{k}: RGB must be in 0..255')
        _, sat, lum = colorsys.rgb_to_hsv(*rgb)
        glass = mat in ('glass','lens')
        field(d,'Integer','bmt-version',2)
        field(d,'Integer','bmt-surfMat',2 if glass else 0)
        for prop, val in [('painted',not glass),('aero',False),('hasColliders',False)]:
            field(d,'Boolean','bmt-'+prop,val)
        field(d,'Single','bmt-custom-mass',0)
        field(d,'Single','bmt-tint',{'glass':.47,'lens':.16}.get(mat,1))
        field(d,'Single','bmt-thickness',fmt(thickness))
        hue = field(d,'Color','bmt-hue')
        for tag, val in zip('RGB',rgb):
            ET.SubElement(hue,tag).text = fmt(val)
        field(d,'Single','bmt-sat',fmt(sat))
        field(d,'Single','bmt-lum',fmt(lum))
        field(d,'String','bmt-TransformHolder')
        field(d,'Boolean','bmt-centerCom',False)
        field(d,'String','edges','|'.join(ring))
        field(d,'Integer','materialIndex',0)
    ET.indent(root,space='    ')
    return ET.tostring(root,encoding='utf-8',xml_declaration=True), expected

def validate(path, budget, expected=None):
    root = ET.parse(path).getroot()
    blocks = list(root.find('Blocks'))
    ids = {b.get('guid').lower():int(b.get('id')) for b in blocks}
    counts = collections.Counter(ids.values())
    if (len(ids)!=len(blocks) or counts[0]!=1 or not counts[73]
            or counts[73]+1>budget or set(counts)!={0,71,72,73}):
        raise ValueError(f'Invalid block counts or duplicate GUIDs: {counts}')
    used = collections.Counter()
    for b in blocks:
        i = int(b.get('id'))
        if i not in (72,73):
            continue
        data = {x.get('key'):x.text for x in b.find('Data')}
        refs = [data['start'],data['end']] if i==72 else data['edges'].split('|')
        if (len(set(refs))!=len(refs) or (i==73 and len(refs) not in (3,4))
                or any(ids.get(x.lower())!=i-1 for x in refs)):
            raise ValueError('Invalid edge or node references')
        used.update(x.lower() for x in refs)
    if any(not used[k] or (v==72 and used[k]>2) for k,v in ids.items() if v in (71,72)):
        raise ValueError('Unused control or edge shared more than twice')
    surfaces = dict(read_bsg(path))
    if expected is not None and surfaces.keys()!=expected.keys():
        raise ValueError('Skin IDs changed')
    drift, verts = 0., []
    for gid, spec in surfaces.items():
        v, f = Surface(spec).mesh()
        if not np.isfinite(v).all():
            raise ValueError(gid+' non-finite surface')
        verts.append(v)
        if expected is not None:
            k, src = expected[gid]
            a, b = Surface(src).mesh()
            if not np.array_equal(f,b) or v.shape!=a.shape:
                raise ValueError(str(k)+' tessellation changed')
            drift = max(drift,float(np.linalg.norm(v-a,axis=1).max()))
            if drift>1.e-4:
                raise ValueError(str(k)+' export drift exceeds 0.0001 game units')
    size=np.ptp(np.vstack(verts),axis=0)
    if not size[0]>max(size[1:]):
        raise ValueError('Expected the longitudinal axis along X')
    return dict(parts=counts[73]+1, blocks=dict(counts), dimensions=size.tolist(),
                max_drift=drift if expected is not None else None,
                sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())

def publish(parts, path, budget=300, palette=None, core=(0,.34,0), *, replace=False):
    """Write only a local BSG. The default refuses to overwrite other saves."""
    path=Path(path)
    if path.suffix.lower()!='.bsg' or np.shape(core)!=(3,):
        raise ValueError('Expected .bsg and a 3D core position')
    data, expected = document(parts, path.stem, budget, palette, core)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        tmp=Path(temp)/path.name
        tmp.write_bytes(data)
        report=validate(tmp,budget,expected)
        if replace:
            tmp.replace(path)
        else:
            with path.open('xb') as f:
                f.write(data)
    return report
