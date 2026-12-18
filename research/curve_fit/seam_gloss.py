from seam_best import *

if __name__=='__main__':
    ref=reference()
    for file,seam,lighting in [('g16_0_1p7x1.6',.72,.18),('g16_0_1p7x1.6',2.,.18),
                               ('g16_0_1p7x1.6',1.5,.45),('g16_60_1p7x0.9',1.5,.23)]:
        design=data(file)
        dims=dims_for(design)
        q=None
        for strength in [.55,6.,70.]:
            q=run(ref,*design,dims,.00032,q,seam=seam,lighting=lighting,steps=155,reg=.0001,constraint=strength)
            if strength>=6 and np.array_equal(dims,dims_for((q,*design[1:]))):break
        check(ref,q,*design[1:],.00032,'gloss'+file[4:6]+str(seam))
