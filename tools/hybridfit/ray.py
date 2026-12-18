# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
import sys,os
from pathlib import Path
import numpy as np
def engine(mesh):
    try:import embreex
    except ModuleNotFoundError:
        root=Path(os.environ.get('LP_RAYLIB',Path.home()/'Documents/ChatGPT/bsg/work/surface_math/raylib'))
        if (root/'embreex').is_dir():sys.path.insert(0,str(root))
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    return RayMeshIntersector(mesh)
def cast(engine,origin,dirs):
    points,ids,_=engine.intersects_location(origin,dirs,multiple_hits=False)
    out=np.full(origin.shape,np.nan)
    out[ids]=points
    return out
