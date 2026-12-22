from pathlib import Path
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
import numpy as np
from coach import Car
from skin import read_bsg, Surface
from audit import audit
from crease_review import classify, tracks, match, crosscheck

class FeatureCheck(unittest.TestCase):
    def runline(self,fn):
        x=np.arange(-60,61,dtype=float)[:,None]*np.ones((1,7))*3
        z=fn(x)
        n=np.stack([-np.gradient(z,3,axis=0),np.ones_like(z)],axis=2)
        n/=np.linalg.norm(n,axis=2,keepdims=True)
        return classify(z,n,np.isfinite(z),3.)

    def test_separate(self):
        f,s,e=self.runline(lambda x:0*x)
        self.assertFalse(f.any() or s.any() or e.any())
        f,s,e=self.runline(lambda x:-.0015*x*x)
        self.assertTrue(s[60].all())
        self.assertFalse(f.any())
        f,s,e=self.runline(lambda x:-.035*abs(x))
        self.assertTrue(np.allclose(f[60],4.,atol=.1))
        self.assertFalse(s[60].any())
        self.assertEqual(len(tracks(f,10)),1)
        f,s,e=self.runline(lambda x:.06*abs(x))
        self.assertTrue((f[60]<-6).all())
        self.assertEqual(len(tracks(f,10)),1)
        f,s,e=self.runline(lambda x:80.*(x>=0))
        self.assertTrue(e.any())
        self.assertFalse(f.any())
        f,s,e=self.runline(lambda x:np.where(abs(x)<5,np.nan,-.1*abs(x)))
        self.assertFalse(f.any())

    def test_sign_and_depth(self):
        f=self.runline(lambda x:-.05*abs(x))[0]
        z=np.zeros_like(f)
        self.assertEqual(match(60,1,f,z,0.,6.,3.),60)
        self.assertIsNone(match(60,1,f,z,0.,-6.,3.))
        self.assertIsNone(match(60,1,f,z,90.,6.,3.))
        self.assertIsNone(match(60,1,f,z,0.,40.,3.))
        z[:,3:]=200.
        self.assertFalse(tracks(f,10,depth=z,pitch=3.))

    def test_keep_warning_with_signed_evidence(self):
        results=[dict(status='返修',evidence=dict(priority=[dict(pair=[6,4]),dict(pair=[4,6])]))]
        crosscheck({'top-obj':[dict(kind='ridge',matched_pairs=[dict(pair=[4,6],indices=[1,2,3])])]},results)
        self.assertEqual(results[0]['status'],'返修')
        notes=results[0]['evidence']['notes']
        self.assertEqual(len(notes),1)
        self.assertIn('凸棱',notes[0])

    def test_two_skin_cover(self):
        c=Car(2.5)
        c.wheel_cover('front_liner', inner=[670,155,-1200],
            lip=[[990,155,-1570],[998,667,-1475],[1000,772,-1200],[998,667,-925],[990,155,-830]],
            mids=[[1030,415,-1605],[1000,745,-1350],[1000,745,-1050],[1030,415,-795]],
            spine=[770,640,-1200])
        original=c.build()
        changes=c.tune_starts()
        for item in changes.values():
            self.assertGreater(item['after'],item['before'])
        for name,part in c.build().items():
            self.assertEqual(set(map(tuple,part[2])),set(map(tuple,original[name][2])))
            self.assertEqual(set(map(tuple,part[3])),set(map(tuple,original[name][3])))
        c.band('deck',[680,930,300],[680,850,1600])
        c.backing('intake',[[700,450,600],[700,680,600],[700,700,1100],[700,500,1100]])
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'arch.bsg'
            r=c.save(p,7,palette={'backing':(255,255,255)})
            self.assertEqual(r['groups']['wheel_cover'],4)
            self.assertEqual(r['groups']['backing'],1)
            self.assertEqual(r['blocks'][72],22)
            self.assertLess(r['max_drift'],1e-4)
            blocks=list(ET.parse(p).iter('Block'))
            ids=[b for b in blocks if b.get('id')=='73']
            for b in blocks:
                if b.get('id') in ('71','72'):
                    self.assertEqual(set(b.find('Transform/Scale').attrib.values()),{'1'})
            for i,b in enumerate(ids):
                scale=b.find('Transform/Scale').attrib
                self.assertEqual(scale,dict.fromkeys('xyz','0.1' if i==4 else '0.000001'))
                if i!=4:
                    self.assertTrue(all(float(ch.text)==0 for ch in b.find("Data/*[@key='bmt-hue']")))
            self.assertFalse(audit(p,7)['normal_suspects'])
            for _,spec in read_bsg(p):
                self.assertTrue(np.isfinite(Surface(spec).mesh()[0]).all())
            self.assertFalse(audit(p,7,True)['covers']['ok'])
            c.axle('tyre',860,365,-1200,365,235)
            second=p.parent/'with_wheels.bsg'
            c.save(second,9)
            check=audit(second,9,True)['covers']
            self.assertTrue(check['ok'],check)
            self.assertEqual(check['backing_count'],5)
            self.assertEqual(len(check['wheel_pairs']),2)
            sidecar=second.with_suffix('.parts.json')
            data=json.loads(sidecar.read_text())
            data['index'][0]['group']='floor'
            sidecar.write_text(json.dumps(data))
            self.assertFalse(audit(second,9,True)['covers']['ok'])

if __name__=='__main__':unittest.main()
