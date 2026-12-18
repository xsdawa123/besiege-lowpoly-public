from seam16 import *

if __name__=='__main__':
    ref=reference()
    for deg,parity,dim in [(0,1,[5,5,7]),(0,0,[5,5,7]),(35,0,[5,6,7]),(60,1,[5,6,7]),(0,1,[5,5,6])]:
        tag='g16_'+str(deg)+'_'+str(parity)
        keys=np.load(dest/(tag+'init.npz'))['keys']
        design=data(tag)
        optimize(ref,design,np.array(dim)[keys],.00055,.36,tag+'p'+str(dim[-1]),steps=130,reg=.00018)
