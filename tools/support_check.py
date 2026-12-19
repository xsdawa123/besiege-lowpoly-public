"""Source-referenced annular support profiles and a full cap visibility sweep."""
import numpy as np
import trimesh as tr
from hybridfit.ray import cast, engine


def profile(pad, source, center, radii, sectors=144, samples=5):
    """Measure the actual receiving surface under a shoulder in source units, Y up."""
    center = np.asarray(center, float)
    radii = np.asarray(radii, float)
    if (center.shape != (2,) or radii.shape != (2,) or not np.isfinite(center).all()
            or not np.isfinite(radii).all() or not 0 < radii[0] < radii[1]
            or sectors < 8 or samples < 2):
        raise ValueError("expected XZ centre, positive radial interval and enough rays")
    theta = np.arange(sectors) * (2*np.pi / sectors)
    xz = center + (np.column_stack([np.sin(theta), -np.cos(theta)])[:,None,:] *
                   np.linspace(*radii, samples)[None,:,None])
    origins = np.zeros((sectors*samples, 3))
    origins[:, [0,2]] = xz.reshape(-1,2)
    origins[:, 1] = max(m.bounds[1,1]+m.scale for m in (pad,source))
    dirs = np.tile([0.,-1.,0.], (len(origins),1))
    h, ref = [cast(engine(m),origins,dirs)[:,1] for m in (pad,source)]
    valid = np.isfinite(h) & np.isfinite(ref)
    row = dict(rays=len(h), misses=int((~valid).sum()))
    if valid.all():
        delta = (ref-h).reshape(sectors,samples)
        row.update(recess=float(max(0.,delta.max())), excess=float(max(0.,-delta.min())),
                   p95=float(np.percentile(abs(delta),95)),
                   worst_sector=int(np.argmax(np.max(abs(delta),axis=1))))
    return row


def support_gate(parts, source, cfg, state):
    if cfg is None:
        return
    opts = dict(cfg)
    names = opts.pop("nodes")
    limit = float(opts.pop("max_error"))
    if not names or not np.isfinite(limit) or limit <= 0:
        raise ValueError("missing support or invalid tolerance")
    row = profile(tr.util.concatenate([parts[k] for k in names]),source,**opts)
    state["support"] = row
    if row["misses"] or max(row["recess"],row["excess"]) > limit:
        state["issues"].append("support")


def cap_region(arc, extra, limit, resolution=340, views=10, phase=.5):
    """Freeze bounds and rotate view axes around the initial shoulder, not around props."""
    if views < 6 or not 0 <= phase < 1:
        raise ValueError("invalid azimuth sweep")
    rim = arc.actual()[0,:,-1].reshape(-1,3)
    pts = np.vstack([rim,rim*[-1,1,1]]) + [arc.mid,0,0]
    pad = arc.size * np.array([.105,.048,.074])
    az = 2*np.pi*(np.arange(views)+phase)/views
    eyes = [[np.sin(t),el,np.cos(t)] for el in (.28,.72) for t in az]
    return dict(name="perimeter",nodes=list(dict.fromkeys(arc.pos+arc.neg+list(extra))),
                eyes=eyes, low=(pts.min(0)-pad).tolist(), high=(pts.max(0)+pad).tolist(),
                resolution=resolution,max_fraction=limit)
