# Besiege LowPoly | Copyright (c) 2026 xsd
"""Compare isolated components with one pixel lattice and source-derived views."""
import argparse
from pathlib import Path
from scipy.ndimage import minimum_filter, maximum_filter
import numpy as np
import trimesh as tr
from autoview import frame, select
from hybridfit.codec import load, dump
from hybridfit.ray import engine
from optics import project
from parts import digest
from residual import readback
from visual import inventory, selector


def projected(tree, origins, rays):
    tri = tree.intersects_first(origins, rays)
    return tri, tri >= 0


def crossings(who):
    """Count short A-B-A ownership reversals in directly visible foreground."""
    changes = 0
    for axis in (0,1):
        panels = np.moveaxis(who,axis,0)
        for width in range(1, min(4, len(panels)-1)):
            a,b,c,d = panels[:-width-1], panels[1:-width], panels[width:-1], panels[width+1:]
            zigzag = (a>=0)&(b>=0)&(a!=b)&(a==d)&(b==c)
            if width==3:
                zigzag &= b==panels[2:-2]
            changes += int(zigzag.sum())
    return changes


def compare(source, versions, pixels, seed, scenes=None):
    """Split error by direction. Wall area is evidence, not a defect count."""
    if pixels < 100 or len(versions) != 2:
        raise ValueError('Need two versions and sufficient resolution')
    axes, warnings = frame(source.triangles)
    bounds = np.stack([np.minimum.reduce([m.bounds[0] for m in [source]+[v[0] for v in versions]]),
                       np.maximum.reduce([m.bounds[1] for m in [source]+[v[0] for v in versions]])])
    span = np.linalg.norm(bounds[1]-bounds[0])
    anchor = engine(source)
    trees = [engine(v[0]) for v in versions]
    assemblies = [engine(item[0]) for item in scenes] if scenes else trees
    # The exact principal axes catch end-on defects. Obliques reveal overlap.
    directions = np.vstack([axes, select(source.triangles, axes, seed, count=4)])
    rows = []
    for i, direction in enumerate(directions):
        for eye in (direction, -direction):
            o, d, shape = project(bounds, eye, pixels, 2*span)
            _, ref = projected(anchor, o, d)
            if not ref.any():
                raise ValueError('No source pixels. Isolate smaller regions or increase resolution.')
            row = dict(eye=eye, axis=i if i<3 else None, shape=shape, reference=int(ref.sum()))
            for index,(label,tree,(_,wall,owner)) in enumerate(zip(('before','after'),trees,versions)):
                tri, mask = projected(tree, o, d)
                common = ref & mask
                # The two halves of the mesh are distinct sheets. Their rim can
                # become a visible strip even when there is no hole in the model.
                on_wall = np.zeros(len(mask),bool)
                on_wall[common] = wall[tri[common]]
                # Only a wall next to a different sheet within the projected
                # component counts as a possible seam. Keep all walls separately.
                who = np.where(common,owner[tri],-1).reshape(shape)
                near = maximum_filter(who,size=3)!=minimum_filter(who,size=3)
                interior = minimum_filter(who,size=3,mode='constant',cval=-1)>=0
                strips = (near & interior).ravel() & on_wall
                if scenes:
                    scene, border, classes, members, keys = scenes[index]
                    rays=o+d*(-scene.scale*2)
                    hits=assemblies[index].intersects_first(rays,d)
                    identity=np.where(hits>=0,classes[hits],-1).reshape(shape)
                    member=(hits>=0)&members[hits]
                    relevant=member&ref
                    # Keep outer rim hits outside the reference silhouette too.
                    edges=border[hits]
                    exposed_ids=member&(edges>=0)
                    labels=classes[hits[exposed_ids]]*4+edges[exposed_ids]
                    unique, counts=np.unique(labels,return_counts=True)
                    edge_hits={f'{keys[k//4]}/{k%4}':int(n) for k,n in zip(unique,counts)}
                    touch=maximum_filter(identity,size=3)!=minimum_filter(identity,size=3)
                    solid=minimum_filter(identity,size=3,mode='constant',cval=-1)>=0
                    exposed=(touch&solid).ravel()&relevant&(edges>=0)
                    # Only interior runs bounded by the same visible component.
                    reversals=crossings(np.where(relevant.reshape(shape),identity,-1))
                else:
                    exposed=strips
                    edge_hits={}
                    reversals=crossings(who)
                row[label] = dict(assembly_rim=int(exposed.sum()), edge_hits=edge_hits,short_runs=reversals,
                                  iou=float(common.sum()/(ref|mask).sum()),
                                  missing=int((ref&~mask).sum()), extra=int((mask&~ref).sum()),
                                  wall_pixels=int(on_wall.sum()), rim_pixels=int(strips.sum()))
            row['change'] = row['after']['iou']-row['before']['iou']
            rows.append(row)
    result = dict(bounds=bounds, warnings=warnings, views=rows)
    for tag in ('before','after'):
        values = np.array([v[tag]['iou'] for v in rows])
        result[tag] = dict(mean=float(values.mean()), lowest=float(values.min()),
                           assembly_rim=sum(v[tag]['assembly_rim'] for v in rows),
                           short_runs=sum(v[tag]['short_runs'] for v in rows),
                           rim_pixels=sum(v[tag]['rim_pixels'] for v in rows),
                           wall_pixels=sum(v[tag]['wall_pixels'] for v in rows))
        totals = {}
        for view in rows:
            for key, count in view[tag]['edge_hits'].items():
                totals[key]=totals.get(key, 0)+count
        result.setdefault('edge_hits', {})[tag]=totals
    result['worst_change'] = min(v['change'] for v in rows)
    result['review'] = result['worst_change']<0 or any(
        result['after'][k]>result['before'][k] for k in ('assembly_rim','short_runs'))
    return result


def snapshot(folder):
    parts, names = readback(folder)
    records = load(folder/'skins.json')['records']
    return dict(zip(names,parts,strict=True)), records


def rim_edges(mesh, record):
    """Index the sheet edges in control-point order. A hull loses this correspondence."""
    w,h = record['grid']
    n = (w+1)*(h+1)
    faces = mesh.faces
    edges = np.full(len(faces), -1, dtype=np.int32)
    if len(mesh.vertices)!=2*n:
        if record['kind']=='prism3' and len(mesh.vertices)==6:
            return edges, False
        raise ValueError('Unexpected sheet topology')
    walls = (faces.min(1)<n)&(faces.max(1)>=n)
    rows, cols = np.divmod(faces % n, w+1)
    for i, test in enumerate((rows==0,cols==w,rows==h,cols==0)):
        edges[walls&test.all(1)]=i
    if np.any(walls & (edges<0)):
        raise ValueError('Unmapped sheet wall')
    return edges, True


def region_keys(meshes, region):
    names = set(meshes)
    if region:
        keys = set(selector(meshes,region['prefixes']))
        exclude, include = set(region.get('exclude',[])), set(region.get('include',[]))
        if exclude-keys or include-names or include & exclude:
            raise ValueError('Stale component assignment')
        names = (keys-exclude)|include
    if not names:
        raise ValueError('Empty comparison region')
    return names


def component(snapshot, region, full=False):
    meshes, records = snapshot
    names = region_keys(meshes, region)
    chosen, walls = [], []
    for key,m in meshes.items():
        if key not in names:
            continue
        chosen.append(m)
        edges, _ = rim_edges(m, records[key])
        walls.append(edges if full else edges>=0)
    if not chosen:
        raise ValueError('Empty comparison region')
    return tr.util.concatenate(chosen), np.concatenate(walls), np.repeat(np.arange(len(chosen)),[len(w) for w in walls])


def run(project, protocol, before, after, regions, pixels, seed):
    cfg, rows, ids = inventory(project,protocol)
    with np.load(project/'input/mesh.npz') as raw:
        vtx, faces = raw['v'], raw['f']
    regions_by_name = {v['name']:v for v in cfg['regions']}
    if not regions or set(regions)-set(regions_by_name)-{'all'}:
        raise ValueError('Select one or more protocol regions or all for the assembly')
    files = [project/'input/mesh.npz',protocol,protocol.with_name('plan.json')]
    files += [project/'input/input.json', project/'inventory/faces.npz', project/'inventory/inventory.json']
    for folder in (before,after):
        files += [folder/'skins.json', folder/'skins.blocks.xml']
        if (folder/'author.json').exists():
            files.append(folder/'author.json')
            if load(folder/'author.json')['obj'] != cfg['obj_hash']:
                raise ValueError('Wrong candidate source')
        if (folder/'all.glb').exists():
            files.append(folder/'all.glb')
            if digest(folder/'all.glb') != load(folder/'skins.json')['glb_sha256']:
                raise ValueError('Stale preview')
    hashes = [digest(p) for p in files]
    snapshots = [snapshot(f) for f in (before,after)]
    full=[component(s,None,full=True) for s in snapshots]
    excluded=[[k for k,m in meshes.items() if not rim_edges(m,records[k])[1]]
              for meshes,records in snapshots]
    result = dict(hashes=hashes,seed=seed,pixels=pixels,regions={},unmapped_rims=excluded)
    for name in regions:
        region = regions_by_name.get(name)
        mask = np.ones(len(ids),bool) if region is None else np.isin(
            ids,[i for i,r in enumerate(rows) if r['name'] in region['sources']])
        src = tr.Trimesh(vtx,faces[mask],process=False)
        src.remove_unreferenced_vertices()
        versions = [component(s,region) for s in snapshots]
        scenes=[]
        for (meshes,_), (scene, wall, owner) in zip(snapshots,full):
            included = region_keys(meshes, region)
            members = np.array([key in included for key in meshes])[owner]
            scenes.append((scene,wall,owner,members,list(meshes)))
        result['regions'][name] = compare(src,versions,pixels,seed+name,scenes)
    if hashes != [digest(p) for p in files]:
        raise ValueError('Comparison inputs changed')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('project','protocol','before','after','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--regions',nargs='+',required=True)
    parser.add_argument('--pixels',type=int,default=420)
    parser.add_argument('--seed',required=True)
    args=vars(parser.parse_args())
    out=args.pop('output')
    if out.exists():
        parser.error('Use a fresh output path')
    report=run(**args)
    dump(out,report)
    for region,row in report['regions'].items():
        print(region,row['before'],row['after'],row['worst_change'])
    if any(report['unmapped_rims']) or any(row['review'] for row in report['regions'].values()):
        raise SystemExit(2)
