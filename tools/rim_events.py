# Besiege LowPoly | Copyright (c) 2026 xsd
"""Discover visible discontinuities without a list of part pairs.

Use the same fixed camera array and reference in both passes. Measures are
pixel events, not counts of distinct physical cracks. Diagnostic only.
"""
from collections import Counter

import numpy as np
import trimesh as tr
from scipy.ndimage import maximum_filter, minimum_filter
from hybridfit.ray import engine
from optics import project
from profile_evidence import first_hit


def edges(depth, owner, normal, ref, ref_normal, pitch, cosine=.64):
    """Attribute sharp transitions to both owners. Ignore nearby source creases."""
    if not np.isfinite(pitch) or pitch<=0 or not -1<=cosine<=1:
        raise ValueError('Invalid sampling parameters')
    valid = np.isfinite(ref)
    unsupported = (~valid) | (np.abs(depth-ref)>8*pitch)
    possible = Counter()
    abrupt = np.zeros_like(valid)
    for axis in (0,1):
        a,b = adjacent(axis)
        abrupt[a] |= (np.abs(ref[a]-ref[b])>2*pitch) | (
            (ref_normal[a]*ref_normal[b]).sum(2)<cosine)
    guard = maximum_filter(abrupt | ~valid, size=5)
    # A missing hit within a contiguous source area gets its own diagnostic.
    inside = ~guard & np.isfinite(depth)
    bg = (~np.isfinite(depth)) & ~guard & (minimum_filter(np.nan_to_num(np.abs(ref-depth),nan=np.inf),3)<8*pitch)
    for axis in (0,1):
        a,b = adjacent(axis)
        pair = (owner[a]!=owner[b]) & inside[a] & inside[b]
        depth_jump = np.abs(depth[a]-depth[b])>1.45*pitch
        hard = (normal[a]*normal[b]).sum(2)<cosine
        for tag,flag in [('step',depth_jump),('angle',hard & ~depth_jump)]:
            hit = pair & flag & ~(unsupported[a] | unsupported[b])
            if hit.any():
                pairs = np.sort(np.stack([owner[a][hit],owner[b][hit]],1),axis=1)
                for (i,j),count in zip(*np.unique(pairs,axis=0,return_counts=True)):
                    possible[int(i),int(j),tag] += int(count)
    return possible, int(bg.sum())


def adjacent(axis):
    s,t = [slice(None)]*2,[slice(None)]*2
    s[axis],t[axis] = slice(None,-1),slice(1,None)
    return tuple(s),tuple(t)


def scan(source, parts, eyes, pixels=1000):
    if not parts or not isinstance(pixels,int) or pixels<16:
        raise ValueError('Invalid parts or pixel count')
    names = list(parts)
    mesh = tr.util.concatenate(list(parts.values()))
    who = np.repeat(np.arange(len(names)),[len(m.faces) for m in parts.values()])
    trees = [engine(m) for m in (source,mesh)]
    total = Counter()
    views = []
    for eye in eyes:
        eye = np.asarray(eye,float)
        if eye.shape!=(3,) or not np.isfinite(eye).all() or np.linalg.norm(eye)<1e-10:
            raise ValueError('Invalid camera axis')
        eye = eye/np.linalg.norm(eye)
        o,d,shape = project(source.bounds,eye,pixels,source.scale*2)
        step = np.linalg.norm(o[1]-o[0])
        def hit(m,tree):
            dep,idx = first_hit(m,tree,o,d,shape)
            normal = m.face_normals[idx]
            return dep,idx,normal*np.where(normal@eye<0,-1.,1.)[...,None]
        ref,_,rn = hit(source,trees[0])
        dep,idx,n = hit(mesh,trees[1])
        ids = np.where(idx<0,-1,who[idx])
        count,bg = edges(dep,ids,n,ref,rn,step)
        total.update(count)
        views.append(dict(eye=eye.tolist(),samples=sum(count.values()),background=bg))
    if not views:
        raise ValueError('Missing cameras')
    return dict(views=views,pixels=pixels,events=sum(total.values()),
                pairs=[(names[i],names[j],tag,count) for (i,j,tag),count in total.most_common()])
