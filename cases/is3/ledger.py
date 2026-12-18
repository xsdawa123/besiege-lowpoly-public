from mesh import *
r=Path(sys.argv[1]);a=read(r/'review.json');q=read('plan.json');src=r.name=='source'
m=read(r/'measure.json');los=[]
for i,(j,b) in enumerate(zip(a['parts'],m)):
 k,desc=b['name'].split()
 n=sorted([(np.linalg.norm(np.array(h['center'])-b['center']),h['name']) for h in m if h!=b])[:3]
 props=[w['name'] for w in read('interfaces.json') if i in w['parts']]
 j.update(status='observed' if src else ('simplified' if b['units'] else 'omitted'),observation=desc,dimensions='上下界 '+str(np.round(b['bounds'],4).tolist())+' 长轴 '+str(np.round(b['axes'][0],4).tolist())+' 截面 '+str(b['cuts']),interfaces='邻近 '+','.join(h for d,h in n)+' 检查窗 '+','.join(props),tradeoff='按可见轮廓分配预算，内构和紧固件简化' if src else ('映射 '+str(b['units'])+' ，省略微小表面结构' if b['units'] else '省去独立表达，详见取舍表'),evidence=[f'{i}.png',f'cut{i}.png'])
 if not src and not b['units']:los.append(k)
print('omissions',los);save(r/'review.json',a)
