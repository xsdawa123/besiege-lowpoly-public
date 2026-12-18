# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from mesh import *
x,y,z=c.T;rows=[];notes={};used=np.zeros(len(c),bool)
def put(name,*groups,mask=True):
 a=np.isin(g,groups)&mask&~used;assert a.any(),name
 used[a]=True;rows.append(dict(name=name,select=dict(face=np.nonzero(a)[0].tolist())));k,d=name.split();notes[k]=d
put('bow 双斜面汇聚成尖首',0,mask=z>1.67)
put('aft 后舱斜甲与检修盖',0,12,13,48,90,mask=z< -2.55)
put('bel 下车体和斜底',0,mask=y<1.08)
put('deck 双肩折面和散热格栅',0,14)
put('inside 隐藏内构',1)
put('beam 左侧圆木',15)
put('light 左侧前灯和喇叭',20,21,22,23)
put('extra 首上两片备用履带板',91,92)
put('cable 车尾双绳',49,50)
for a,k in enumerate('LR'):
 put(k+'track 直段假履带保留独立转折位置',59+a);rows[-1]['role']='track'
 put(k+'wheels 六个负重轮和五个端轮托轮',*([2,3,4,5,6,75,77,79,81,83,85] if not a else [7,8,9,10,11,87,89,96,98,100,102]))
 put(k+'arms 负重轮悬挂向前倾斜',*([74,76,78,80,82,84] if not a else [86,88,95,97,99,101]))
 put(k+'wing 前翼子板下卷',*([16,25,36,26,27] if not a else [17,37,38,57,58]))
 put(k+'skirt 薄裙板两端下降',*([24,28,33,34,35,41] if not a else [18,19,29,30,31,32]))
 put(k+'rack 侧上工具舱',*([40,51,52,53] if not a else [39,54,55,56]))
 put(k+'mud 后挡泥板和尾灯',*([42,44,45,93] if not a else [43,46,47,94]))
n=len(rows)
put('base 低座圈和底面',61,mask=y<1.521)
put('roof 顶板和后置机枪座',61,mask=y>2.23)
put('rear 炮塔尾部圆弧',61,mask=z<.12)
put('Lcheek 左侧铸造弧面',61,mask=x>0)
put('Rcheek 右侧铸造弧面',61)
put('lip 炮盾上缘',62)
put('lids 双舱盖不等高',63,65)
put('ant 偏置天线',64)
put('root 非对称炮盾和同轴孔',66,69)
put('tube 炮管及制退器',67,68)
put('mg 朝后机枪和侧置弹箱',70,71,72,73)
assert used.all(),np.unique(g[~used])
save('notes.json',notes);save('plan.json',rows)
save('layers.json',dict(lower=list(range(n)),upper=list(range(n,len(rows)))))
# Keep the source and candidate windows identical for the reproduction.
save('interfaces.json',read('window-spec.json'))
r=dict(prow=[[-1.61,.46,1.74],[1.61,1.57,3.64]],turret=[[-1.49,1.51,-.76],[1.49,2.31,2.32]],mantlet=[[-.67,1.52,1.83],[.67,2.26,2.71]],roof=[[-.98,2.19,-.8],[.98,2.96,1]],stern=[[-1.62,.43,-3.6],[1.62,1.88,-2.17]],port=[[.91,-.02,-3.3],[1.66,1.45,3.28]],starboard=[[-1.66,-.02,-3.3],[-.91,1.45,3.28]],gun=[[-.21,1.59,5.81],[.21,2.01,6.57]],roll=[[.8,.78,2.25],[1.69,1.42,3.56]])
save('focus.json',r);save('regions.json',r)
