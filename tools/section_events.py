# Besiege LowPoly | Copyright (c) 2026 xsd
"""Locate repeated drops by consensus across independent mesh sections."""
import numpy as np
from scipy.signal import find_peaks
from hybridfit.ray import engine,cast


def drops(mesh, starts, axis, normal, length, min_spacing, min_drop, pitch, support=.6):
    axis=np.asarray(axis,float);normal=np.asarray(normal,float);starts=np.asarray(starts,float)
    frame=np.array([axis,normal])
    if (frame.shape!=(2,3) or not np.allclose(frame@frame.T,np.eye(2),atol=1.e-7)
        or starts.ndim!=2 or starts.shape[1]!=3 or len(starts)<3 or not np.isfinite(starts).all()
        or not 0<support<=1 or not 0<pitch<min_spacing/10<length/10 or not min_drop>0):
        raise ValueError('Invalid section geometry or resolution')
    t=np.arange(0,length,pitch)
    locations=starts[:,None,:]+t[None,:,None]*axis
    origins=locations.reshape(-1,3)+normal*(mesh.scale+np.max(abs((mesh.bounds.mean(0)-starts)@normal)))
    hits=cast(engine(mesh),origins,np.broadcast_to(-normal,origins.shape).copy())
    height=(hits.reshape(locations.shape)-locations)@normal
    # Compare robust medians on each side. A brief dark slot cannot count as a full step.
    r=max(2,int(round(min_spacing*.06/pitch)))
    if len(t)<6*r+1:raise ValueError('Too few stations')
    strips=np.lib.stride_tricks.sliding_window_view(height,6*r+1,axis=1)
    left=np.median(strips[:,:,:2*r],axis=-1)
    right=np.median(strips[:,:,-2*r:],axis=-1)
    delta=left-right
    # Prefer a genuine transition near the centre over a slot touching one outer window.
    centre=height[:,3*r:3*r+delta.shape[1]]
    transition=np.logical_and(centre<=left+min_drop*.4,centre>=right-min_drop*.4)
    coherent=np.mean(transition,axis=0)
    score=np.median(np.where(np.isfinite(delta),delta,0),axis=0)
    frac=np.mean(delta>=min_drop,axis=0)
    score=np.minimum(score,2*min_drop)*(.4+.6*coherent)
    score[frac<support]=0
    idx=find_peaks(score,height=min_drop,distance=min_spacing/pitch)[0]
    events=[]
    for i in idx:
        use=delta[:,i]>=min_drop
        use &= np.isfinite(delta[:,i])
        if use.mean()<support:continue
        mid=i+3*r
        # Refine the change point by a threshold crossing, avoiding the first
        # raw sample of an unrelated occlusion on either flank.
        local=height[use,mid-3*r:mid+3*r+1]
        lower=local<(.5*(left[use,i]+right[use,i]))[:,None]
        edges=np.argmax(lower,axis=1)+mid-3*r
        if not lower.any(axis=1).all():continue
        events.append(dict(distance=float(np.median(t[edges]-.5*pitch)),support=float(use.mean()),
                           before=float(np.median(left[use,i])),after=float(np.median(right[use,i]))))
    return events
