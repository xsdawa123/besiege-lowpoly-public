# Besiege LowPoly | Copyright (c) 2026 xsd
"""Read-only V5/V6 save inspection. Never infer correspondence from XML order."""
from dataclasses import asdict
from collections import Counter
from xml.etree import ElementTree as ET
import numpy as np
from hybridfit.codec import load, checked, sample, Spec, read_bsg
from residual import straight_triangle
from parts import digest


def read_save(folder, data, save, cfg):
    """X_game = rotation @ (X_source * factor) + translation. Lengths in source units."""
    root = ET.parse(save).getroot()
    blocks = root.find('Blocks')
    if root.tag != 'Machine' or blocks is None:
        raise ValueError('expected a machine, not a blocks fragment')
    ids = [b.get('guid','').strip().lower() for b in blocks]
    if '' in ids or len(set(ids)) != len(ids):
        raise ValueError('duplicate or missing block GUID')
    types = Counter(b.get('id') for b in blocks)
    info = cfg.get('save_frame', {})
    f = float(info.get('factor', data['game_units_per_source']))
    rot = np.asarray(info.get('rotation', np.eye(3)),float)
    off = np.asarray(info.get('translation', np.zeros(3)),float)
    if (not 0 < f < np.inf or rot.shape != (3,3) or off.shape != (3,) or
        not np.isfinite(off).all() or not np.allclose(rot.T@rot,np.eye(3),atol=1e-7,rtol=0)
        or np.linalg.det(rot) < 0):
        raise ValueError('invalid save frame')
    records = data['records']
    lookup = info.get('guids')
    if lookup is None:
        lookup = dict(zip(records, (g for g,_ in read_bsg(folder/'skins.blocks.xml')), strict=True))
    actual = dict(read_bsg(save))
    if (set(lookup) != set(records) or len(actual) != len(records) or
            set(g.lower() for g in lookup.values()) != set(actual)):
        raise ValueError('need a one-to-one GUID mapping for all saved skins')
    span = max(np.ptp(np.vstack([r['spec']['nodes'] for r in records.values()]),axis=0))
    limit = float(info.get('tolerance', span*1.e-6/data['game_units_per_source']))
    if not 0 < limit < np.inf:
        raise ValueError('invalid save deviation limit')
    errors, issues, parts, updated = {}, [], {}, {}
    for key, row in records.items():
        sp = actual[lookup[key].lower()]
        original = Spec(**row['spec'])
        before, after = checked(original), checked(sp)
        if sp.thickness != 10 or sp.version != original.version:
            raise ValueError('unexpected thickness or surface version: '+key)
        grid = [after.width, after.height]
        change = grid != [before.width,before.height]
        edges = [e.straight for e in before.edges] != [e.straight for e in after.edges]
        if change or edges:
            issues.append('retessellated:'+key)
        if row['kind']=='circle' and any(e.straight for e in after.edges):
            issues.append('straightened circle:'+key)
        vertices, faces = after.mesh()
        expected, triangles = before.mesh()
        delta = None
        if vertices.shape == expected.shape and np.array_equal(faces,triangles):
            delta = float(np.linalg.norm((vertices-off)@rot/f-expected/data['game_units_per_source'],axis=1).max())
        if delta is None or not np.isfinite(delta) or delta > limit:
            issues.append('preview drift:'+key)
        errors[key] = dict(grid=grid, changed_grid=change, changed_edges=edges, max_distance=delta)
        m = sample(sp,f)
        if m.volume < 0:
            m.invert()
        if not m.is_volume and row['kind']=='prism3':
            m = straight_triangle(sp,f,m)
        if not m.is_volume:
            raise ValueError('invalid saved volume: '+key)
        m.vertices = (m.vertices-off/f)@rot
        parts[key] = m
        updated[key] = dict(row, spec=asdict(sp), grid=grid,
                            curved_edges=sum(not e.straight for e in after.edges))
    if cfg.get('vehicle') and types['35'] != 1:
        # Extra armour may be legitimate. Never auto-exempt all blocks of a type.
        issues.append('verify unique body ballast and separate other ballast roles')
    report = dict(sha256=digest(save), counts=dict(types), skins=errors, tolerance=limit,
                  issues=issues, scope='geometry_only', attachments='unchecked', gameplay='unchecked')
    return parts, dict(data,records=updated,game_units_per_source=f), report
