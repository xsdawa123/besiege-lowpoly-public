from seamfit import *

def dims_for(design):
    return np.array([[Surface(s).width,Surface(s).height] for s in make(*design,.00055)])

if __name__=='__main__':
    ref=reference()
    for file,seam in [('g16_0_1p7',.9),('g16_0_1p7',1.6),('g16_35_0p7',1.),('g16_60_1p7',.9),('g18_0_0',.9)]:
        design=data(file)
        optimize(ref,design,dims_for(design),.00032,seam,file+'x'+str(seam),steps=170,reg=.00004)
