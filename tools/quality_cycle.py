# Besiege LowPoly | Copyright (c) 2026 xsd
"""Freeze drafts, check independent partitions, try bounded surface repairs.
The sole positive result is a model-bound decision after a complete cycle.
"""
from pathlib import Path
import secrets
import numpy as np
from parts import digest, read, write
from hybridfit.codec import dump, Spec
from feature_contract import PROTOCOLS, protocol, missing


def identity(folder):
    return [digest(folder/n) for n in ('skins.json','skins.blocks.xml','all.glb')]


def planned_edges(cfg):
    groups = {}
    for row in cfg.get('seams',[]):
        pair = sorted(f'{key}/{edge}' for key,edge,side in (row['a'],row['b']))
        if pair[0]==pair[1] or any(set(pair)&set(edges) for edges in groups.values()):
            raise ValueError('Duplicate continuous edge '+str(pair))
        groups[' + '.join(pair)] = pair
    return groups


def inspect_design(records, cfg):
    """No automatic retopology. Keep non-smooth joins outside the solve."""
    edges = planned_edges(cfg)
    unlocked = {}
    issues = []
    for item in cfg.get('seams',[]):
        lines = []
        for key, edge, face in [item['a'],item['b']]:
            sp = records[key]['spec']
            if edge not in range(4) or face not in (-1,1) or len(sp['nodes'])!=4:
                raise ValueError('Invalid panel or edge '+key)
            lines.append(np.array([sp['nodes'][edge],sp['mids'][edge],sp['nodes'][(edge+1)%4]]))
        a,b = lines
        shared = np.array_equal(a,b) or np.array_equal(a,b[::-1])
        if not shared and item.get('design')!='offset':
            issues.append('unshared controls '+str(item['a'])+' / '+str(item['b']))
        if item.get('solve'):
            if item['design']!='shared' or not shared:
                continue
            for key in (item['a'][0],item['b'][0]):
                if unlocked.setdefault(key,item['solve'])!=item['solve']:
                    raise ValueError('Part belongs to multiple rigid groups: '+key)
    return edges, unlocked, issues


def reasons(report, cfg):
    """Also handles evidence imported for diagnostics. Never approve from one report."""
    result = list(report['flags'])
    result.extend('missing '+k for k in missing(cfg))
    if report.get('status')!='checked':
        result.append('audit not clear')
    if report.get('surface',{}).get('status')!='no_trigger':
        result.append('source feature hold')
    if report.get('direction_losses'):
        result.append('view regression')
    for name,region in report['regions'].items():
        limit = .97 if name=='all' else .95
        if not region.get('views') or region['iou'] < limit:
            result.append('region below target '+name)
    for i,s in enumerate(report.get('seams',[])):
        if s['failed']:
            result.append('boundary '+str(i))
    return sorted(set(result))


def protected(root, folder):
    """Only compare untouched baseline artifacts. Include the measurement lock."""
    return dict(model=identity(folder), contract=digest(root/'structure.lock.json'))


def conflicts(root, ledger, units):
    import structure
    from paired_views import region_keys
    owned = structure.assign(ledger,units)
    from parts import partition
    _, source = partition(root/'inventory',root/'plan.json')
    failures = []
    for tag in PROTOCOLS:
        path = protocol(root,tag)
        rows, labels = partition(root/'inventory',path.with_name('plan.json'))
        names = {r['name']:i for i,r in enumerate(rows)}
        cfg = read(path)
        for region in cfg['regions']:
            mask = np.isin(labels,[names[n] for n in region['sources']])
            expected = {k for i in np.unique(source[mask]) for k in owned[ledger[i]['name']]}
            if tag=='fine' and region_keys(units,region)!=expected:
                failures.append('wrong isolated region '+region['name'])
    return failures


def propose(root, folder, dest, cfg, mode, ledger, key):
    from visual import emit
    from paired_views import snapshot
    from skin_network import fit, wrap_edges
    from optics import raw_mesh
    import structure
    data = read(folder/'skins.json')
    geo, rec = snapshot(folder)
    groups, islands, _ = inspect_design(rec,cfg)
    locked = set(cfg.get('locked_panels',[]))
    if locked-set(rec):
        raise ValueError('Check locked panel names')
    if mode!='profiles' and (not islands or not set(islands)-locked):
        return dict(reason='No eligible continuous group. Rebuild the measured interfaces in the author script.')
    # A solver may change other edges incident to these vertices. Never silently include
    # an unregistered seam between two panels just because their coordinates coincide.
    registry = {}
    for name,group in islands.items():
        sp = rec[name]['spec']
        for j,mid in enumerate(sp['mids']):
            ends = sorted(tuple(sp['nodes'][k]) for k in (j,(j+1)%4))
            k = (group, *ends, tuple(mid))
            registry.setdefault(k,[]).append(f'{name}/{j}')
    for edge in registry.values():
        if len(edge)>1 and sorted(edge) not in groups.values():
            return dict(reason='Undeclared common edge. Classify it first.',edges=edge)
    specs = {k:Spec(**r['spec']) for k,r in rec.items()}
    scale = data['game_units_per_source']
    args = (specs,geo,islands,locked.intersection(islands),scale)
    if mode=='profiles':
        from surface_search import propose as search
        proposed,detail=search(root,specs,geo,rec,cfg,scale,key)
        islands={k:'free' for k in cfg['repair_panels']}
    elif mode in ('tangent','tangent_outline'):
        from tangent_fit import propose as tangent_proposal
        from shared_edges import propagate
        try:
            proposed,detail=tangent_proposal(specs,cfg['seams'],locked,scale)
        except ImportError as error:
            return dict(reason='Missing tangent solver dependency: '+str(error))
        if mode=='tangent_outline':
            # Keep solved control networks fixed while recovering the silhouette on
            # separately authorized sheets. Same aperture and design checks on replay.
            from hybridfit.codec import sample
            groups=cfg.get('outline_groups',{})
            if not groups or not isinstance(groups,dict) or set(groups)-set(specs) or set(groups)&set(islands):
                raise ValueError('Declare separate outline_groups by panel before solving')
            if not all(isinstance(g,str) and g.strip() for g in groups.values()):
                raise ValueError('Missing rigid group for outline adjustment')
            if not read(root/'inventory/inventory.json').get('feature_watch'):
                raise ValueError('Outline recovery needs source ownership')
            _,ids,_,_=structure.source(root)
            assigned=structure.assign(ledger,geo)
            labels={k:i for i,r in enumerate(ledger) for k in assigned[r['name']]}
            free={k:('outline',v) for k,v in groups.items()}
            islands.update(free)
            pinned=set(islands)-set(free) | (locked & set(free))
            meshes={k:sample(v,scale) for k,v in proposed.items()}
            trial=fit(raw_mesh(root),proposed,meshes,islands,pinned,scale,seed=key,ownership=(ids,labels),
                      pixels=480,limit=.005,reach=.009,coupling=20,outline_weight=32.)
            if trial is None:
                return dict(reason='No non-folding silhouette recovery')
            proposed,outline=trial
            detail=dict(tangent=detail,outline=outline,training_seed=key)
    elif mode=='wrap':
        proposed,detail = wrap_edges(*args)
    else:
        ownership=None
        if read(root/'inventory/inventory.json').get('feature_watch'):
            _,ids,_,_=structure.source(root)
            assigned=structure.assign(ledger,geo)
            labels={k:i for i,r in enumerate(ledger) for k in assigned[r['name']]}
            ownership=(ids,labels)
        trial = fit(raw_mesh(root),*args,seed=key,ownership=ownership,
                    outline_weight=8. if mode=='outline' else 0.)
        if trial is None:
            return dict(reason='No non-folding fit')
        proposed,detail = trial
    if mode in ('tangent','tangent_outline'):
        followers=set(cfg.get('edge_followers',[]))
        if followers & locked:raise ValueError('Locked follower')
        proposed=propagate(specs,proposed,set(islands),followers)
        islands.update({k:'follow' for k in followers})
    from shared_edges import broken,unapproved
    lost=unapproved(broken(specs,proposed),cfg,mode)
    if lost:return dict(reason='Shared boundary would split',lost=lost)
    changes = [k for k,s in proposed.items() if not all(
        np.array_equal(getattr(s,x),getattr(specs[k],x)) for x in ('nodes','mids'))]
    if not changes:
        return dict(reason='No eligible movement',metrics=detail)
    if set(changes)-set(islands) or locked.intersection(changes):
        raise ValueError('Unexpected solver edits')
    built = emit(dest,{k:(s,rec[k]['kind']) for k,s in proposed.items()},scale,data['layers'])
    structure.replay(root,ledger,built,dest)
    return dict(changed=changes,metrics=detail)


def certify(root, candidate, out, history, pixels, budget, ledger, mode):
    import visual, contour_guard, rim_visibility, shape_advice
    from paired_views import snapshot
    out.mkdir()
    snapshot_id = protected(root,candidate)
    geo, records = snapshot(candidate)
    cfg = read(protocol(root,'main'))
    groups,_,design = inspect_design(records,cfg)
    problems = conflicts(root,ledger,geo)
    # Wrap compensation deliberately separates midplanes, and the resulting outer
    # faces must pass the identical seam, normal and visibility checks.
    if mode!='wrap':
        problems.extend(design)
    elif history:
        _,original = snapshot(root/history['base'])
        problems.extend(inspect_design(original,cfg)[2])
    if history:
        from shared_edges import contract,unapproved
        shared=contract(snapshot(root/history['base'])[1],records)
        dump(out/'edge-contract.json',shared)
        if unapproved(shared['lost'],cfg,mode):problems.append('Lost original common edges')
    if history and protected(root,root/history['base'])!=history['frozen']:
        raise ValueError('Frozen baseline changed')
    fresh = secrets.token_hex(12)
    # Recheck the seed and pixel density of every earlier round. The final seed is chosen
    # only after the controls have been frozen.
    before = root/history['base'] if history else None
    schedule = list(history['schedule']) if history else [('main','assembly',pixels),('fine','detail',pixels)]
    schedule.append(('main',fresh,pixels))
    reports, guards, previous = [], [], []
    plans = {}
    for idx,(tag,key,res) in enumerate(schedule):
        path = protocol(root,tag)
        settings = read(path)
        ref = root/history['reports'][tag]/'flowlines.json' if history else None
        if ref and digest(ref)!=history['references'][tag]:
            raise ValueError('Historical join evidence changed')
        dest = out/f'{idx:03d}-{tag}'
        report = visual.audit(root,candidate,path,dest,budget,res,key,ref,before)
        reports.append(report)
        problems.extend(tag+' '+msg for msg in reasons(report,settings))
        plans.setdefault(tag,str(dest.relative_to(root)))
    if history and cfg.get('corner_normals_sha256'):
        from normal_trials import stripe_replay
        from curve_review import corner_mesh
        from optics import raw_mesh
        path=root/'input/corner_normals.npy'
        if digest(path)!=cfg['corner_normals_sha256']:raise ValueError('Stale reference normals')
        surface=corner_mesh(raw_mesh(root),np.load(path,allow_pickle=False))
        past,past_records=snapshot(before)
        for side,folder in [('baseline',root/history['reports']['main']),('candidate',root/plans['main'])]:
            probes=read(folder/'flowlines.json')['shading']['jumps']
            strips=stripe_replay(surface,past,past_records,geo,records,probes)
            dump(out/(side+'-stripes.json'),strips)
            if strips['regressed'] or strips['unverified']:
                problems.append(side+' lighting changed or unverified')
    # Keep the same source datums across trials, including zones where no
    # candidate seam was detected. Report independent losses per region.
    if cfg.get('detail_checks'):
        import part_relief
        from optics import raw_mesh
        prior_geo=snapshot(before)[0] if before else None
        groups_report=part_relief.survey(root,raw_mesh(root),geo,cfg,prior_geo)
        dump(out/'part-relief.json',groups_report)
        # The isolated mesh can expose deliberate truncations behind a neighbour.
        # Require source datums to adjudicate these, not a zero count on hidden faces.
        review_names=part_relief.issues(groups_report)
        dump(out/'part-review.json',review_names)
        for name,record in groups_report.items():
            if 'unverified' in record:problems.append('unverified relief '+name)
        if review_names and not cfg.get('relief_windows'):
            problems.append('inspect isolated relief findings and record assembled relief windows')
    if cfg.get('relief_windows'):
        from relief_sections import review
        from optics import raw_mesh
        import trimesh as tr
        older=snapshot(before)[0] if before else None
        survey,issues=review(raw_mesh(root),tr.util.concatenate(list(geo.values())),cfg['relief_windows'],older)
        dump(out/'relief.json',survey)
        problems.extend('relief '+key+' '+str(v) for key,v in issues.items())
        if cfg.get('corner_normals_sha256'):
            from fixed_light import checkpoint
            fields,flags=checkpoint(root,cfg,geo,records,before)
            dump(out/'fixed-light.json',fields)
            problems.extend('fixed-light '+name+' '+str(v) for name,v in flags.items())
    walls = rim_visibility.run(before or candidate,candidate,16)
    walls['joins'] = rim_visibility.joins(walls,groups)
    dump(out/'walls.json',walls)
    if walls['after']['unmapped'] or any(r['after']>0 for r in walls['joins'].values()):
        problems.append('unmapped or exposed wall on continuous surface')
    if history:
        # Replay all original contour settings, then add independent oblique fans.
        for row in history.get('guards',[]):
            path = root/row['file']
            if digest(path)!=row['hash']:
                raise ValueError('Historical contour evidence changed')
            previous.append(read(path))
        for tag in PROTOCOLS:
            path = protocol(root,tag)
            old = [r for r in previous if r['protocol'][0]==digest(path)]
            trials = [(r['seed'],r['pixels'],r['pairs'],r['phases'],r['fan']) for r in old]
            if not trials:
                trials = [(schedule[0 if tag=='main' else 1][1],pixels,6,1,1)]
            if tag=='main':
                trials.append((digest(root/'input/mesh.npz')+'/postflight',max(512,pixels),8,1,2))
            for args in dict.fromkeys(trials+[(fresh,pixels,6,1,1)]):
                seed,size,pairs,phases,fan = args
                g = contour_guard.run(root,path,before,candidate,size,pairs,seed,phases,fan)
                guards.append(g)
                dump(out/f'guard{len(guards)}.json',g)
    decision = shape_advice.review(reports,guards,previous,walls if guards else None,repair=bool(previous))
    import structure
    structure.verify(root,budget)
    if protected(root,candidate)!=snapshot_id or (history and protected(root,before)!=history['frozen']):
        raise ValueError('Draft or baseline changed during inspection')
    decision['issues'] = sorted(set(problems))
    if problems and decision['status']=='checked':
        decision['status']='review'
    decision.update(candidate=str(candidate.relative_to(root)), mode=mode, frozen=snapshot_id,
                    repair_order=[str((root/p/'repair_order.json').relative_to(root)) for p in plans.values()])
    tasks = []
    for idx,report in enumerate(reports):
        steps = dict(report=f'{idx:03d}-{schedule[idx][0]}', seed=report['seed'],
                     seams=[s for s in report['seams'] if s['failed']],
                     light_windows=report.get('light_review',[]),
                     surface=report.get('flowlines',{}),
                     landmarks=[r for r in report.get('landmarks',[])
                                if any(f['failed'] for f in r['features'])],
                     local_losses=report['direction_losses'],
                     probes=[p for p in report['probes'] if p['failed']],
                     regions=[k for k,v in report['regions'].items()
                              if v['iou'] < (.97 if k=='all' else .95)])
        tasks.append(steps)
    dump(out/'repair.json',dict(tasks=tasks,issues=decision['issues'],order=decision['repair_order']))
    dump(out/'decision.json',decision)
    # The first source draft stays frozen even when its score is poor. Never replace
    # the protected reference with a losing repair.
    state = dict(base=history['base'] if history else str(candidate.relative_to(root)),
                 frozen=history['frozen'] if history else snapshot_id,
                 reports=history['reports'] if history else plans, schedule=schedule,
                 guards=[dict(file=str(f.relative_to(root)),hash=digest(f)) for f in sorted(out.glob('guard*.json'))])
    state['references'] = {k:digest(root/v/'flowlines.json') for k,v in state['reports'].items()}
    return decision,state


def save_state(root, history):
    path = root/'cycle.json'
    tmp = path.with_suffix('.tmp')
    dump(tmp,history)
    tmp.replace(path)


def cycle(root, candidate, budget, pixels):
    import structure
    from contour_guard import changed
    from paired_views import snapshot
    ledger = structure.verify(root,budget)
    state_path = root/'cycle.json'
    history = read(state_path) if state_path.exists() else None
    if history:
        if protected(root,root/history['base'])!=history['frozen']:
            raise ValueError('Frozen baseline or observation contract changed. Start a new measured run.')
        if not changed(snapshot(root/history['base'])[0],snapshot(candidate)[0]):
            raise ValueError('Identical to frozen baseline. Revise the measured controls first.')
    out = candidate/'quality'
    out.mkdir()
    log = dict(status='incomplete',attempts=[])
    dump(out/'result.json',log)
    settings = read(protocol(root,'main'))
    modes=['author','tangent','wrap','fit','outline']
    if settings.get('outline_groups'):
        modes.insert(2,'tangent_outline')
    if settings.get('repair_panels'):
        modes.insert(1,'profiles')
    for mode in modes:
        dest = candidate if mode=='author' else out/mode
        attempt = dict(mode=mode, status='pending')
        log['attempts'].append(attempt)
        if mode!='author':
            try:
                proposal = propose(root,candidate,dest,settings,mode,ledger,secrets.token_hex(10))
            except (ValueError,FloatingPointError,np.linalg.LinAlgError) as error:
                proposal = dict(reason=str(error))
            attempt['proposal'] = proposal
            if 'changed' not in proposal:
                attempt['status']='blocked'
                dump(out/'result.json',log)
                continue
        if history and not changed(snapshot(root/history['base'])[0],snapshot(dest)[0]):
            attempt.update(status='blocked',reason='No change after decoding')
            dump(out/'result.json',log)
            continue
        location = out/(mode+'-checks')
        decision,state = certify(root,dest,location,history,pixels,budget,ledger,mode)
        attempt.update(status=decision['status'],decision=str((location/'decision.json').relative_to(root)),
                       issues=decision['issues'],repair_order=decision['repair_order'])
        log['status']='needs_author_repair'
        if decision['status']=='checked':
            log.update(status='checked',selected=decision['candidate'],frozen=decision['frozen'])
            # A successful revision becomes the floor for subsequent author drafts.
            if history:
                state.update(base=decision['candidate'],frozen=decision['frozen'],guards=[])
                state['reports']={k:str((location/f'{i:03d}-{k}').relative_to(root))
                                  for i,k in enumerate(PROTOCOLS)}
                state['references']={k:digest(root/p/'flowlines.json') for k,p in state['reports'].items()}
        if log['status']=='checked':
            state.update(approved=decision['candidate'],decision=attempt['decision'],
                         decision_hash=digest(location/'decision.json'))
        elif history and history.get('approved'):
            for field in ('approved','decision','decision_hash'):
                state[field]=history[field]
        history=state
        save_state(root,state)
        dump(out/'result.json',log)
        if log['status']=='checked':
            break
    print(log['status'],out/'result.json',flush=True)
    return log


def require_pass(root, folder):
    history = read(root/'cycle.json')
    if (history.get('approved')!=str(folder.relative_to(root)) or protected(root,folder)!=history['frozen']
            or digest(root/history['decision'])!=history['decision_hash']
            or read(root/history['decision'])['status']!='checked'):
        raise ValueError('No complete quality decision for this candidate')
