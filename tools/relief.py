"""Fit proposed changes against frozen assembly windows. All work goes to a new folder."""
from pathlib import Path
import shutil, copy, sys, json, hashlib
import numpy as np
import trimesh as tr
from hybridfit.codec import load,dump,entry,sample,checked,Spec,write_records
from hybridfit.tracks import verify,protected
from parts import partition,digest
from residual import readback
from seams import defects,topology
from interfaces import compare,project
from assembly import check
from setback import check as sections

def solid(sp,factor):
    m=sample(sp,factor)
    if m.volume<0:m.invert()
    if not m.is_volume or defects(sp):raise ValueError('fold or invalid solid')
    return m

def meshes(model):
    scene=tr.load(model,force='scene',process=False)
    out={}
    for k in scene.graph.nodes_geometry:
        mat,key=scene.graph[k];out[k]=scene.geometry[key].copy().apply_transform(mat)
    return out

def copy_inputs(root,path,rows):
    path.mkdir()
    for name in ('input/input.json','input/mesh.npz','inventory/faces.npz','inventory/inventory.json','interfaces.json',
                 'layers.json','track-baseline.json','frame.json','setbacks.json','regions.json'):
        if (root/name).is_file():
            (path/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(root/name,path/name)
    dump(path/'plan.json',rows)

class Fit:
    def __init__(self,root,folder,out,budget=150):
        self.root,self.folder,self.out=map(Path,(root,folder,out))
        root,folder,out=self.root,self.folder,self.out
        self.budget=budget
        self.rows,self.ids=partition(root/'inventory',root/'plan.json')
        if self.rows!=load(folder/'plan.json'):raise ValueError('stale mapping')
        self.meta=load(folder/'skins.json')
        self.rec=self.meta['records'];self.scale=self.meta['game_units_per_source']
        self.labels={v.get('node',f'part_{i:03}'):v for i,v in enumerate(load(folder/'units.json'))}
        self.author=meshes(folder/'all.glb')
        if digest(folder/'all.glb')!=self.meta['glb_sha256']:raise ValueError('stale controls')
        self.locks=verify(root,self.rows,self.ids,self.author,folder/'all.glb')
        self.fixed={k for i in self.locks for k in self.rows[int(i)]['units']}
        self.geo=dict(zip(*readback(folder)[::-1],strict=True))
        self.owners={k:i for i,row in enumerate(self.rows) for k in row['units']}
        if self.geo.keys()!=self.owners.keys():raise ValueError('stale records')
        raw=np.load(root/'input/mesh.npz');self.tri=raw['v'][raw['f']]
        inv=load(root/'inventory/inventory.json')
        if inv['source']!=digest(root/'input/mesh.npz') or inv['mapping']!=digest(root/'inventory/faces.npz'):raise ValueError('stale inventory')
        out.mkdir(parents=True,exist_ok=False)
        self.before=check(root,folder/'all.glb',out/'before',budget)
        self.windows=[]
        for grid,path in [(1,root/'interfaces.json'),(2,out/'before/fine.json')]:
            for i,c in enumerate(load(path)):
                with np.load(out/f'before/x{grid}/{i}.npz') as d:
                    a,b=d['src'],d['dst']
                self.windows.append((grid,c,a,b,compare(a,b,c)[0]))
        self.attempts=[]
    def spec(self,k):return Spec(**self.rec[k]['spec'])
    def coords(self,k):
        sp=self.spec(k);u=checked(sp);p,n=u.grid()
        d=np.median((u.machine(p+n*u.h)-u.machine(p)).reshape(-1,3),0)/self.scale
        return np.array(sp.nodes)/self.scale,np.array(sp.mids)/self.scale,d.astype(float)
    def choose(self,variants,parents,scope):
        # Keep original source samples and test both resolutions even for an initially passing window.
        cache={};best=None
        for params,S in variants:
            if self.fixed.intersection(S):raise ValueError('locked tracks')
            changed={self.owners[parents.get(k,k)] for k in S}
            if not changed.issubset(scope):raise ValueError('unexpected part')
            result={'parameters':params,'flags':[],'error':0.}
            self.attempts.append(result)
            try:
                parts={k:solid(sp,self.scale) for k,sp in S.items() if sp is not None}
                for grid,c,a,b,old in self.windows:
                    if not changed.intersection(c['parts']):continue
                    fixed=tuple(k for i in c['parts'] for k in self.rows[i]['units'] if k not in S)
                    tag=(grid,c['name'],fixed)
                    if tag not in cache:
                        cache[tag]=project(np.concatenate([np.empty((0,3,3))]+[self.geo[k].triangles for k in fixed]),c)
                    dst=cache[tag].copy()
                    for k,m in parts.items():
                        if self.owners[parents.get(k,k)] in c['parts']:
                            np.maximum(dst,project(m.triangles,c),out=dst)
                    rec=compare(a,dst,c)[0]
                    if rec['flags']:result['flags'].append([grid,c['name'],rec['flags']])
                    valid=np.isfinite(a)&np.isfinite(dst)
                    result['error']+=float((sum(rec[t] for t in ['high','deep','extra','missing'])+
                        .1*np.minimum(1,abs(a[valid]-dst[valid])/c['tolerance']).sum())/a.size)
                score=(len(result['flags']),result['error'])
                if best is None or score<best[0]:best=(score,S,result)
            except (ValueError,RuntimeError) as e:result['invalid']=str(e)
        if best is None or best[0][0]:
            dump(self.out/'trials.json',self.attempts);raise ValueError('No passing profile. See trials.json')
        best[2]['chosen']=True
        return best[1]
    def export(self,S,parents,report):
        if self.fixed.intersection(S):raise ValueError('locked tracks')
        out=self.out;stage=out/'candidate';stage.mkdir()
        rows=copy.deepcopy(self.rows);records=copy.deepcopy(self.rec);labels=copy.deepcopy(self.labels)
        geo=self.author.copy()
        for k,sp in S.items():
            parent=parents.get(k,k)
            if parent in self.fixed:raise ValueError('locked parent')
            names=rows[self.owners[parent]]['units']
            if sp is None:
                if len(names)<2:raise ValueError('cannot remove last unit')
                names.remove(k);del geo[k],records[k],labels[k];continue
            if k not in records:
                names.append(k);labels[k]=self.labels[parent].copy()
            elif parent!=k:raise ValueError('renamed output')
            labels[k]['kind']='circle' if k in self.rec and self.rec[k]['kind']=='circle' and k not in parents.values() else 'coons'
            records[k]=entry(sp,labels[k]['kind'],[parent])
            geo[k]=solid(sp,self.scale)
        if len(geo)>self.budget:raise ValueError('budget')
        def save(G,path):
            scene=tr.Scene()
            for k in records:scene.add_geometry(G[k],geom_name=k,node_name=k)
            scene.export(path)
        copy_inputs(self.root,out/'project',rows)
        dump(stage/'plan.json',rows)
        dump(stage/'units.json',[dict(labels[k],node=k) for k in records])
        save(geo,stage/'all.glb')
        report['xml_drift']=write_records(stage,records,self.scale)
        actual=dict(zip(*readback(stage)[::-1],strict=True))
        save(actual,stage/'readback.glb')
        report['volume']=topology(actual,S)
        report['baseline']=self.before['flags']
        report['changed']=sorted(S);report['removed']=[k for k in S if S[k] is None]
        report['parents']=parents;report['count']=len(records)
        report['trials']=self.attempts
        for key in ('all','readback'):
            model=stage/(key+'.glb')
            data=meshes(model)
            if key=='readback':
                # The game can subdivide a straight prism. Match every locked XML control and
                # test its real surface, retaining the authoring eight corners for the hash.
                for k in self.fixed:
                    if records[k]!=self.rec[k] or not np.array_equal(data[k].vertices.astype('f'),self.geo[k].vertices.astype('f')):
                        raise ValueError('track mesh changed '+k)
                    data[k]=geo[k]
                save(data,stage/'readback-check.glb');model=stage/'readback-check.glb'
            if verify(self.root,rows,self.ids,data,model)!=self.locks:raise ValueError('fingerprints')
            result=check(out/'project',model,out/key,self.budget)
            report[key]=result
            report[key]['sections']=sections(out/'project',model,self.root/'setbacks.json',out/(key+'-sections.json'))
        report['locked']=self.locks
        report['frozen']={k:digest(self.root/k) for k in ('interfaces.json','setbacks.json','track-baseline.json','plan.json','input/mesh.npz')}
        report['readback_hash']=digest(stage/'readback.glb')
        report['status']='review'
        dump(out/'report.json',report)
        locked_only={f'x{grid} '+c['name']+' '+','.join(r['flags']) for grid,c,a,b,r in self.windows if r['flags'] and
                     any(str(i) in self.locks for i in c['parts'])}
        for key in ('all','readback'):
            if set(report[key]['flags'])!=locked_only or not report[key]['sections']:raise ValueError('review '+key+' checks')
        report['status']='locked_warnings_remain' if locked_only else 'checked'
        dump(out/'report.json',report)
        return actual
