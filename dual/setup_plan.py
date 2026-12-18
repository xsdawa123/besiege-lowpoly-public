from pathlib import Path as P
p=P('m7.py').read_text().replace("Scene('input')","Scene(sys.argv[2])")
p=p.replace(' C([j*.574',' start=len(s.items)\n C([j*.574').replace(' p(1.16,',' bind(53 if j>0 else 54,start)\n p(1.16,')
p=p.replace('B(-.19,.19','start=len(s.items)\nB(-.19,.19').replace('B(-.882','bind(15,start)\nB(-.882')
p=p.replace('s.save(sys.argv[1])','save(s)')
P('plan.py').write_text(p)
p=P('probe.py').read_text().replace("out={'step'", """if mode=='reserved':
 dirs=np.random.default_rng(93271).normal(size=(4,3))
 step=np.sort(box[1]-box[0])[1]/213
out={'step'""")
P('probe.py').write_text(p)
