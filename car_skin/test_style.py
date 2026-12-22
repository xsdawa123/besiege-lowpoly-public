"""Regression checks for local appearance review. No user models or network required."""
import unittest
import numpy as np
from PIL import Image,ImageDraw
from shape_check import fair
from style_review import (View,measure_track,longest,light_metrics,diagonal_ids,
                          slivers,surface_breaks,role,grow,strokes)

class Appearance(unittest.TestCase):
    def test_shallow_ridge(self):
        front=np.zeros((60,60))
        front[24,10:33]=4.2
        xs=np.arange(10,33)
        def read(dst):
            return measure_track(front,dst,xs,np.arange(15,38),3,4)
        self.assertFalse(read(front)[-1])
        self.assertFalse(read(np.roll(front,3,axis=0))[-1])
        self.assertTrue(read(-front)[-1])
        self.assertTrue(read(np.roll(front,8,axis=0))[-1])
        smooth=front.copy()
        smooth[24,10:28]=.6
        result=read(smooth)
        self.assertTrue(result[-1])
        self.assertEqual(longest(result[5]),18)
        self.assertTrue(read(front*0)[-1])
        flat=np.zeros_like(front)
        self.assertFalse(measure_track(flat,flat,xs,np.arange(15,38),3,4)[-2])

    def test_lamps(self):
        def lamp(tip):
            im=Image.new('1',(260,130))
            d=ImageDraw.Draw(im)
            d.line([(30,10),(112,66),(102,120)],fill=1,width=12)
            d.line([(112,66),tip],fill=1,width=12)
            return np.asarray(im)
        ref=lamp((230,12))
        self.assertEqual(light_metrics(ref,ref),(1.,1.))
        self.assertLess(min(light_metrics(ref,lamp((230,66)))),.75)
        self.assertEqual(light_metrics(ref,ref&False),(0.,0.))
        y,x=np.indices((90,280))
        ids=np.where(abs(y-40)<4,1,-1)
        self.assertFalse(diagonal_ids(ids))
        self.assertEqual(strokes(ids==1),0)
        ids[(abs(y-x*.8)<5)&(x<96)]=2
        self.assertEqual(diagonal_ids(ids),[2])

    def test_part_shape(self):
        ids=np.full((170,300),-1)
        ids[45:50,70:205]=0
        ids[60:145,28:146]=1
        ids[152,20:170]=2
        coat=np.ones(3,bool)
        self.assertEqual([i['id'] for i in slivers(ids,coat,1,440,ids>=0)],[0])
        self.assertEqual(slivers(ids,coat,1,440,ids<0),[])
        self.assertFalse(grow(ids==1,3)[-1].any())

    def test_preserve_real_crease(self):
        h,w=60,140
        d=np.ones((h,w))
        j=np.zeros((h,w),int)
        j[:,70:]=1
        n=np.zeros((h,w,3));n[:,:,2]=1
        m=n.copy();m[:,70:]=[0,.5,np.sqrt(.75)]
        paint=np.ones(2,bool)
        view=View((0,0,1),(0,0,0),140,w,h)
        def run(src):
            return surface_breaks((d,src,j),(d,m,j),paint,paint,1,140,d>0,view)[0]
        self.assertEqual(run(m),[])
        compared=run(n)
        self.assertEqual(len(compared),1)
        self.assertTrue(compared[0]['transverse'])
        self.assertEqual(compared[0]['bsg'],30.)

    def test_labels_and_rail(self):
        self.assertEqual(role([('tire','','default'),('','','')],'tire').tolist(),[True,False])
        pts=np.array([[1,1,0],[1,2,10],[1,3,20],[1,4,30]])
        np.testing.assert_allclose(fair(pts),(pts[:-1]+pts[1:])/2)
        with self.assertRaises(ValueError):fair(pts[[0,3,2,1]])

if __name__=='__main__':
    unittest.main()
