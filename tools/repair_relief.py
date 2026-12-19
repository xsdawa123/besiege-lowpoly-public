"""Automatic local repair of measured openings following the shared-edge seam pass."""
from relief import Fit,load,dump,digest,Path,solid,np,sys
from relief_cast import make_cast,verify_rim,slab
from relief_slot import make_slot

def reclaim(fit,S):
    need=len(fit.geo)+sum(k not in fit.geo for k in S)-fit.budget
    if need<=0:return {}
    # Avoid any profile-controlled, locked, singleton or individually mapped part.
    guarded={i for _,c,_,_,_ in fit.windows for i in c['parts']}
    options=[]
    for i,row in enumerate(fit.rows):
        keys=row['units']
        if len(keys)!=2 or i in guarded or any(k in fit.fixed or k in S for k in keys):continue
        k,l=sorted(keys,key=lambda k:fit.geo[k].volume)
        little,big=fit.geo[k],fit.geo[l]
        if fit.rec[k]['kind']==fit.rec[l]['kind']=='circle':
            if little.volume<.12*big.volume and np.argmax(little.extents)==np.argmax(big.extents)==2:
                options.append((little.volume,{k:None}))
        if fit.rec[k]['kind']==fit.rec[l]['kind']=='coons':
            k,l=sorted(keys,key=lambda k:fit.geo[k].bounds[:,2].mean())
            a,b,d=fit.coords(k);e,h,g=fit.coords(l)
            if np.argmax(abs(d))!=0 or np.linalg.norm(d-g)>.04*np.linalg.norm(d):continue
            if not (a[0,2]<a[3,2]<e[3,2] and np.linalg.norm(a[2]-e[1])<.35*big.scale):continue
            q=np.vstack([a[:2],e[2:]])
            t=np.array([b[0],(a[2]+e[1])*.5,h[2],(a[3]+e[0])*.5])
            sp=slab(fit.scale,q+d,t+d,-2*d)
            volume=solid(sp,fit.scale).volume
            if .74<volume/(little.volume+big.volume)<1.26:options.append((abs(volume-little.volume-big.volume),{k:sp,l:None}))
    if len(options)<need:raise ValueError('Insufficient safe budget candidates')
    return {k:s for _,ops in sorted(options,key=lambda o:o[0])[:need] for k,s in ops.items()}

def run(project,model,dest,budget=150):
    model=Path(model)
    if model.name!='all.glb':raise ValueError('Supply all.glb and its sibling XML controls')
    fit=Fit(project,model.parent,dest,budget)
    report={'implementation':{n:digest(Path(__file__).with_name(n+'.py')) for n in ['relief','relief_cast','relief_slot','repair_relief']}}
    S={};parents={}
    for grid,c,a,b,old in fit.windows:
        if grid!=2 or 'fill' not in old['flags'] or any(str(i) in fit.locks for i in c['parts']):continue
        eye=np.cross(c['row'],c['col'])
        if np.allclose(eye,[0,-1,0]):
            idx=max(c['parts'],key=lambda i:len(fit.rows[i]['units']))
            variants,P,scope,info=make_cast(fit,idx,['annulus_b','annulus_c','shell_back'])
            report['rim']=info
        elif np.allclose(eye,[0,1,0]):
            variants,P,scope,info=make_slot(fit,c,a,b,'split_cover')
            report['slot']=info
        else:raise ValueError('unsupported window '+c['name'])
        if set(P).intersection(fit.geo):raise ValueError('new name collision')
        chosen=fit.choose(variants,P,scope)
        if set(chosen).intersection(S):raise ValueError('coupled patches require joint optimization')
        parents.update(P);S.update(chosen)
        print('selected',info,flush=True)
    if not S:raise ValueError('No supported editable fill detected')
    budget_ops=reclaim(fit,S);S.update(budget_ops);report['budget_ops']=sorted(budget_ops)
    actual=fit.export(S,parents,report)
    if 'rim' in report:
        report['rim_checks']=verify_rim(fit,actual,report['rim'],parents)
    dump(fit.out/'report.json',report)
    print(report['status'],report['all']['flags'])
    return report

if __name__=='__main__':
    outcome=run(*sys.argv[1:])
    if outcome['all']['flags']:sys.exit(2)
