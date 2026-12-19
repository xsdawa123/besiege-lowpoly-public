# Besiege LowPoly | Copyright (c) 2026 xsd
"""Source observations independent of budget and candidate geometry."""
from pathlib import Path
import hashlib
import json
import numpy as np
from parts import read, write, digest

PROTOCOLS = ('main', 'fine')
OPTIONAL = ('join','clear','sweeps','continuous_strips','feature_strips',
            'support_band','wall_regions','interior_paths','seams','probes')


def check_features(row, ix, tri, cuts):
    from structure import text
    name = row['name']
    def require(condition, message):
        if not condition:
            raise ValueError(name+' — '+message)
    notes = row.get('view_notes', {})
    require(set(notes)==set(map(str,row['views'])) and all(text(s) for s in notes.values())
            and len(set(notes.values()))>=2, 'record distinct findings for the selected views')
    require(row.get('features'), 'missing source profiles')
    covered, result, seen = set(), [], set()
    for item in row['features']:
        labels = item['trace']
        require(text(item['name']) and item['name'] not in seen and text(item['construction']),
                'name the feature and how it will be built')
        seen.add(item['name'])
        require(len(set(labels))==len(labels)>=3 and set(labels)<=row['anchors'].keys(),
                'trace needs ordered root, transition and end landmarks')
        q = np.asarray([tri[tuple(row['anchors'][k])] for k in labels])
        lengths = np.linalg.norm(np.diff(q,axis=0),axis=1)
        require(np.linalg.matrix_rank(q-q[0])>=2, 'include the transverse profile, not just axial extrema')
        distance, degrees = item['tolerance'], item['degrees']
        require(np.isfinite(distance) and 0<distance<lengths.min() and np.isfinite(degrees)
                and 0<degrees<90 and text(item.get('basis')), 'bound error using the measured feature scale')
        # An actual intersection with the stated section, not just a count of cut triangles.
        sec, face = item['check']
        require(type(sec)==type(face)==int and 0<=sec<9 and face in ix, 'invalid withheld section')
        line = cuts['cut'+str(sec)][cuts['face'+str(sec)]==face]
        require(len(line)==1, 'withheld face does not cross this section')
        point = line[0].mean(axis=0)
        require(np.min(np.linalg.norm(q-point,axis=1))>0, 'withheld point coincides with a control')
        covered.update(labels)
        result.append(dict(name=item['name'], trace=q.tolist(), check=point.tolist(),
                           section=sec, tolerance=distance, degrees=degrees))
    require(covered==set(row['anchors']) and any(p['section']==row['section'] for p in result),
            'link every landmark and the chosen section to a feature')
    return result


def study(root, ledger, ids, tri, freeze):
    from parts import batches
    # Face metadata is signed by parts.check. Only these two fields may change after study.
    evidence = [dict((k,v) for k,v in r.items() if k not in ('count','prefixes')) for r in ledger]
    encoded = json.dumps(evidence,sort_keys=True,allow_nan=False).encode()
    state = dict(contract=digest(Path(__file__)), source=digest(root/'source/manifest.json'),
                 review=digest(root/'source/review.json'), observations=hashlib.sha256(encoded).hexdigest(),
                 profiles={})
    with np.load(root/'source/sections.npz') as z:
        cuts = {k:z[k] for k in z.files if k.startswith(('face','cut'))}
    seen = {}
    for i,ix in batches(ids):
        row = ledger[i]
        notes = tuple(sorted(str(v).strip().casefold() for v in row.get('view_notes',{}).values()))
        if notes and notes in seen:
            if row.get('repeat_of')!=seen[notes]:
                raise ValueError('Duplicate view notes. Observe independently or identify the measured repeat of '+seen[notes])
        else:
            seen[notes]=row['name']
        state['profiles'][row['name']] = check_features(row, ix, tri, cuts)
    path = root/'study.lock.json'
    if freeze:
        if any(r.get('prefixes') or r.get('count')!=0 for r in ledger):
            raise ValueError('Study before allocation. Leave count zero and prefixes empty.')
        write(path,state)
    elif not path.exists() or read(path)!=state:
        raise ValueError('Missing or changed source study. Repeat observation before allocation.')


def measure(local, profiles):
    import trimesh as tr
    results = []
    for p in profiles:
        points = np.array([*p['trace'],p['check']],float)
        projected, dist, _ = tr.proximity.closest_point_naive(local,points)
        a,b = [np.diff(q[:-1],axis=0) for q in (points,projected)]
        denom = np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
        cosine = np.divide((a*b).sum(1),denom,out=-np.ones_like(denom),where=denom>0)
        angles = np.degrees(np.arccos(np.clip(cosine,-1,1)))
        results.append(dict(name=p['name'],distances=dist[:-1].tolist(),withheld=float(dist[-1]),
                            directions=angles.tolist(),failed=bool(dist.max()>p['tolerance']
                            or angles.max()>p['degrees'])))
    return results


def protocol(root, tag):
    return root/tag/'protocol.json'


def missing(cfg):
    from structure import text
    reasons = cfg.get('not_applicable',{})
    return [k for k in OPTIONAL if not cfg.get(k) and not text(reasons.get(k))]


def contracts(root, ledger):
    from visual import inventory
    from detail_review import choose
    import parts
    hashes, partitions = [], []
    _, owners = parts.partition(root/'inventory',root/'plan.json')
    required = {r['name']:r['neighbour'] for r in ledger if r['relation']=='continuous'}
    with np.load(root/'inventory/faces.npz') as index:
        for tag in PROTOCOLS:
            path = protocol(root, tag)
            cfg, rows, ids = inventory(root,path)
            if cfg.get('workflow')!=6 or missing(cfg):
                raise ValueError(f'{tag}: incomplete checks {missing(cfg)}')
            if not all(r['primary'] for r in cfg['regions']):
                raise ValueError('Each registered region must have independent acceptance')
            if any(r['relation']=='opening' for r in ledger) and not (
                    cfg.get('interior_paths') or cfg.get('sweeps') or cfg.get('probes')):
                raise ValueError('Measure the unfilled volume of openings')
            if not cfg.get('detail_checks'):
                raise ValueError('Bind source faces to candidate units before building')
            covered = np.zeros(len(owners),bool)
            measured = set()
            for check in cfg['detail_checks']:
                selected = choose(index,check['select'])
                parts_here = np.unique(owners[selected])
                if len(parts_here)!=1:
                    raise ValueError('Split detail checks by observed part')
                prefixes = set(ledger[parts_here[0]]['prefixes'])
                declared = set(check.get('prefixes',[])) | {k.split('_')[0] for k in check.get('nodes',[])}
                if not declared or declared-prefixes:
                    raise ValueError('Invalid first-hit ownership '+check['name'])
                measured.add(parts_here[0])
                covered |= selected
            # Only verified hidden, non-structural faces can be dispositions. Every leaf
            # still needs its own measured feature and assembled first-hit test.
            for note in cfg.get('detail_notes',[]):
                selected = choose(index,note['select'])
                from structure import text
                if not text(note.get('reason')) or (covered & selected).any():
                    raise ValueError('Hidden face disposition missing or overlaps a test')
                covered |= selected
            if len(measured)!=len(ledger) or not covered.all():
                raise ValueError('Unmeasured source faces in '+tag)
            # Compare actual face sets, independent of row order, filenames and labels.
            groups = {n:j for j,r in enumerate(cfg['regions']) for n in r['sources']}
            if any(r['name'] not in groups for r in rows):
                raise ValueError('Remove exclusions before intake, or account for them in both partitions')
            labels = np.array([groups[r['name']] for r in rows])[ids]
            partitions.append({hashlib.sha256(np.sort(ix).tobytes()).digest()
                               for _,ix in parts.batches(labels)})
            if tag=='fine':
                for _,ix in parts.batches(labels):
                    if len(np.unique(owners[ix]))!=1:
                        raise ValueError('The fine audit must isolate every observed part')
            if tag=='fine' and len(partitions[-1])!=len(ledger):
                raise ValueError('Use exactly one isolated region per observed part')
            members = {p:r['name'] for r in ledger for p in r['prefixes']}
            joins = set()
            from quality_cycle import planned_edges
            planned_edges(cfg)
            if tag=='main':
                seam_plan=cfg.get('seams',[])
            elif cfg.get('seams',[])!=seam_plan:
                raise ValueError('Keep one shared boundary design for both protocols')
            for seam in cfg.get('seams',[]):
                if (seam.get('design') not in ('shared','offset') or not str(seam.get('basis') or '').strip()
                        or (seam.get('solve') and seam['design']!='shared')):
                    raise ValueError('Plan common controls or justify a measured outer offset')
                a,b = [members[seam[k][0].split('_')[0]] for k in ('a','b')]
                joins.add(frozenset((a,b)))
            if any(frozenset(pair) not in joins for pair in required.items()):
                raise ValueError('Register both edges of every continuous interface in '+tag)
            hashes.extend([digest(path),digest(path.with_name('plan.json'))])
    if partitions[0]==partitions[1] and len(ledger)>1:
        raise ValueError('Need distinct assembly and isolated face partitions')
    return hashes
