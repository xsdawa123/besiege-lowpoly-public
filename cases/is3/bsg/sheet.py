from PIL import Image,ImageFont,ImageDraw
from pathlib import Path
f=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',27)
a=Image.new('RGB',(2008,3096),'#202927')
dr=ImageDraw.Draw(a)
for i,name in enumerate(['IS-3   /   确认版模型','IS-3   /   存档回读网格']):
 dr.text((i*1008+28,14),name,font=f,fill='#f1f6f0')
 for k in range(5):a.paste(Image.open(f'compare/{i}/{k}.png'),(i*1008,62+k*608))
a.save('compare/result.png')
a.resize((900,1390),Image.Resampling.LANCZOS).save('compare/check.png')
