# Besiege LowPoly | Copyright (c) 2026 xsd
"""Test a replacement against original sections, with occlusion from unchanged parts."""
import numpy as np
import trimesh as tr
from hybridfit.ray import engine
from hybridfit.codec import checked, sample
from flowlines import orientation
from seam_profiles import trace, continuous, classify
from rail_fit import rim_frame, deform


def fan(rows):
    """Probe the supplied stations, their flanks, and a wider baseline."""
    q=np.vstack([np.asarray(r['frames'],float) for r in rows])
    if (q.ndim!=2 or q.shape[1]!=10 or not np.isfinite(q).all() or
        (q[:,9]<=0).any() or not np.allclose(np.linalg.norm(q[:,3:6],axis=1),1) or
        not np.allclose(np.linalg.norm(q[:,6:9],axis=1),1) or
        not np.allclose((q[:,3:6]*q[:,6:9]).sum(1),0)):
        raise ValueError('Invalid source stations')
    frames=[]
    for offset,width in ((0.,1.),(-.75,1.4),(.75,1.4),(0.,2.)):
        p=q.copy()
        p[:,:3]+=offset*np.cross(q[:,3:6],q[:,6:9])*q[:,9:10]
        p[:,9]*=width
        frames.append(p)
    p=np.vstack(frames)
    return p[:,:3],p[:,3:6],p[:,6:9],p[:,9]


class Trial:
    """The nearest surface along the same ray has the greatest signed height."""
    def __init__(self,src,geo,replace_keys,rows):
        keys=set(replace_keys)
        if not rows or not keys or not keys<=set(geo):
            raise ValueError('Need measured cuts and an explicit replacement group')
        self.keys=keys
        self.frames=fan(rows)
        self.distance=2*max(src.scale,np.linalg.norm(self.frames[0]-src.bounds.mean(0),axis=1).max())
        raw=self.read(src)
        self.keep=continuous(raw)
        if not self.keep.any():
            raise ValueError('No continuous original station')
        self.original=raw[self.keep]
        fixed=[m for k,m in geo.items() if k not in keys]
        self.background=(self.read(tr.util.concatenate(fixed))[self.keep] if fixed else
                         np.full_like(self.original,np.nan))
        self.base=self.score({k:geo[k] for k in keys})

    def read(self,mesh):
        return trace(engine(mesh),self.frames,self.distance)[0]

    def score(self,geometry):
        if set(geometry)!=self.keys:
            raise ValueError('Missing or unexpected replacement geometry')
        edited=self.read(tr.util.concatenate(list(geometry.values())))[self.keep]
        d=np.fmax(self.background,edited)
        delta=np.abs(d-self.original)
        # Count loss of the source plane as an error, even if a slit is now hidden.
        invalid=~np.isfinite(d).all(1)
        failed=classify(d)[0]
        loss=np.nan_to_num(delta,nan=4.).clip(max=4.)
        return dict(missing=int(invalid.sum()),cuts=int(failed.sum()),
                    distance=float(loss.mean()),peak=float(np.mean(np.max(loss,axis=1))),
                    stations=len(d))

    def accept(self,score):
        a=self.base
        return (score['missing']<=a['missing'] and score['cuts']<=a['cuts'] and
                score['distance']<=a['distance'] and score['peak']<=a['peak'] and
                (score['missing']<a['missing'] or score['cuts']<a['cuts']))

    def propose(self,specs,scale,edits,max_step,steps=(.35,.65,1.,1.25)):
        """edits maps each owner to edge indices with three signed displacements.
        Units match source. Protected openings, neighbour edges and views still need a full audit.
        """
        if (set(edits)!=self.keys or not np.isfinite([max_step,scale]).all() or
                min(max_step,scale)<=0 or not steps or not np.isfinite(steps).all() or min(steps)<=0):
            raise ValueError('Invalid trial settings')
        moves={}
        for key,edges in edits.items():
            p=checked(specs[key])
            if not p.quad or not edges:raise ValueError('Expected explicit quad edges')
            moves[key]={}
            for j,nudges in edges.items():
                a=np.asarray(nudges,float)
                if j not in range(4) or a.shape!=(3,) or not np.isfinite(a).all():
                    raise ValueError('Expected three finite offsets')
                _,u,_=rim_frame(p,j,np.array([0.,.5,1.]))
                moves[key][j]=u*a[:,None]*scale
        selected=None
        for gain in steps:
            changed={};geo={}
            for key,offsets in moves.items():
                try:
                    sp=deform(specs[key],{i:v*gain for i,v in offsets.items()})
                    drift=np.vstack([sp.nodes,sp.mids])-np.vstack([specs[key].nodes,specs[key].mids])
                    if np.max(np.linalg.norm(drift,axis=1))>scale*max_step:break
                    q=checked(sp)
                    m=sample(sp,scale)
                    if m.volume<0:m.invert()
                    if not m.is_volume or orientation(m,[q.width,q.height]):break
                except (ValueError,AssertionError):
                    break
                changed[key]=sp;geo[key]=m
            else:
                score=self.score(geo)
                rank=(score['missing'],score['cuts'],score['peak'],score['distance'])
                if self.accept(score) and (selected is None or rank<selected[0]):
                    selected=rank,changed,dict(before=self.base,after=score,gain=gain)
        if selected is None:
            return {},dict(before=self.base,after=self.base,gain=0.)
        return selected[1:]
