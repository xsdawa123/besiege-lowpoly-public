from pathlib import Path
h=Path('D:/LPBench/tools/hybridfit')
def update(p,a,b):
 s=p.read_text(encoding='utf-8-sig')
 assert a in s
 p.write_text(s.replace(a,b,1),encoding='utf8')
p=h/'tracks.py'
update(p,"    return bool(re.search", """    if re.search(r'nontrack_band|spare[_ -]?track|track[_ -]?spare|备用履带',str(name),re.I):return False
    return bool(re.search""")
update(p,"    for i in protected(root,rows,ids):","""    hits=protected(root,rows,ids)
    for i,r in enumerate(rows):
        if any(track(labels.get(k,{}).get('zone','')) for k in r.get('units',[])):hits.add(i)
    for i in hits:""")
update(p,"        result[str(i)]=fingerprint([geo[k] for k in keys])","""        if len(set(keys))!=len(keys) or len(keys)<3:raise ValueError('incomplete track')
        result[str(i)]=fingerprint([geo[k] for k in keys])
        # Every mitred joint shares a full four-corner section.
        loops=[set(map(tuple,np.rint(geo[k].vertices*1e5).astype(int))) for k in keys]
        neighbours=[{j for j,v in enumerate(loops) if len(v & u)==4} for u in loops]
        if any(len(x)!=2 for x in neighbours):raise ValueError('open or branching track '+str(i))
        seen={0}
        while True:
            more=seen.union(*(neighbours[j] for j in seen))
            if seen==more:break
            seen=more
        if len(seen)!=len(keys):raise ValueError('separate left and right track rows')""")
update(h/'__main__.py',"    mesh=tr.load(a.mesh,force='mesh').apply_scale(a.factor)","""    from .tracks import track
    scene=tr.load(a.mesh,force='scene')
    if any(track(s) for s in [a.mesh.stem,*scene.geometry,*scene.graph.nodes_geometry]):
        ap.error('track detected, use explicit straight sections in LPBench')
    mesh=scene.to_geometry().apply_scale(a.factor)""")
update(h/'project.py','    from .tracks import verify,protected','    from .tracks import verify,protected,track')
update(h/'project.py',"'track' in initial[k][1].get('zone','').lower()","track(initial[k][1].get('zone',''))")
