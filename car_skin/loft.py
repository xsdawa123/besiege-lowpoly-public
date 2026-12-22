"""Produce an editable station model from a centred car body, or rebuild its JSON."""
import argparse
import json
from pathlib import Path
import numpy as np
from survey import read_obj,section
from coach import Car
from preview import render_save

def measure(tri,stations):
    if stations<3:
        raise ValueError('Use at least three stations')
    lo,hi=tri[:,:,2].min(),tri[:,:,2].max()
    if hi-lo<=0:
        raise ValueError('No length along author Z')
    rows=[]
    for z in np.linspace(lo+.01*(hi-lo),hi-.01*(hi-lo),stations):
        segments=section(tri,2,z).reshape(-1,2,3)
        if not len(segments):
            continue
        width=np.max(abs(segments[:,:,0]))
        if width<1:
            continue
        # Use the upper envelope of the closed shell on both sides.
        row=[]
        for fraction in (0,.48,.75,.93,1):
            x=fraction*width
            y=[]
            for side in (1,-1):
                a,b=segments[:,0],segments[:,1]
                dx=b[:,0]-a[:,0]
                t=(side*x-a[:,0])/np.where(abs(dx)<1.e-8,1,dx)
                valid=(t>=-1.e-6)&(t<=1.000001)&(abs(dx)>=1.e-8)
                y.extend((a[:,1]+(b[:,1]-a[:,1])*t)[valid])
            if not y:
                # Flag sections that bridge a cavity before using this as the final shell.
                p=segments.reshape(-1,3)
                y=p[np.argmin(abs(abs(p[:,0])-x)),1:2]
            row.append([x,max(y),z])
        base=segments[:,:,1].min()
        row.append([.94*width,min(base,row[-1][1]-5),z])
        rows.append(np.array(row).round(4).tolist())
    if len(rows)<2:
        raise ValueError('No usable sections. Check axes, origin and omitted groups.')
    return rows

def build(model):
    c=Car(model['scale'])
    rows=model['rows']
    skip=set(model.get('skip',[]))
    for i,(a,b) in enumerate(zip(rows,rows[1:])):
        for j in range(len(a)-1):
            name=f'row{i}_{j}'
            if name not in skip:
                c.panel(name,[a[j],a[j+1],b[j+1],b[j]],pair=True,group='loft')
        if model.get('close_floor', False) and f'floor{i}' not in skip:
            c.band(f'floor{i}',a[-1],b[-1],'carbon',group='floor')
    for name,row in [('nose',rows[0]),('tail',rows[-1])]:
        if name in skip:
            continue
        # Fan to a low centre, keeping the bottom and shoulder vertices distinct.
        mid=[0,row[-1][1],row[-1][2]]
        for j,(a,b) in enumerate(zip(row,row[1:])):
            c.panel(f'{name}{j}',[mid,a,b],pair=True,group=name)
    for i,axle in enumerate(model.get('axles',[])):
        c.axle(f'wheel{i}',*axle)
    return c

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',help='OBJ to measure or editable station JSON to rebuild')
    p.add_argument('output',help='new working directory')
    p.add_argument('--budget',type=int,required=True)
    p.add_argument('--front')
    p.add_argument('--up')
    p.add_argument('--origin',nargs=3,type=float,default=(0,0,0))
    p.add_argument('--unit-mm',type=float,default=1000)
    p.add_argument('--scale',type=float,default=2.)
    p.add_argument('--omit')
    p.add_argument('--stations',type=int,default=12)
    p.add_argument('--axle',action='append',type=float,nargs=5,default=[],
                   metavar=('X','Y','Z','R','WIDTH'))
    a=p.parse_args()
    path=Path(a.source)
    out=Path(a.output)
    out.mkdir(exist_ok=False,parents=True)
    if path.suffix.lower()=='.obj':
        if not a.front or not a.up:
            p.error('Set --front and --up for OBJ input')
        verts,groups=read_obj(path,a.front,a.up,a.unit_mm,a.origin,a.omit)
        rows=measure(verts[np.vstack(list(groups.values()))],a.stations)
        model=dict(scale=a.scale,rows=rows,skip=[],axles=a.axle)
    else:
        model=json.loads(path.read_text(encoding='utf-8-sig'))
    (out/'stations.json').write_text(json.dumps(model,indent=2),encoding='utf-8')
    c=build(model)
    r=c.save(out/'rough.bsg',a.budget)
    render_save(out/'rough.bsg',out/'rough.png',width=880)
    print(f"First pass only. {r['parts']} parts including core. Rebuild cavities, separate wings, check tyre clearances and fit the glass.")
