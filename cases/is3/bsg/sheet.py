# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from PIL import Image,ImageFont,ImageDraw
from pathlib import Path
f=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',27)
a=Image.new('RGB',(2008,3096),'#202927')
dr=ImageDraw.Draw(a)
for i,name in enumerate(['IS-3   /   确认版模型','IS-3   /   存档回读网格']):
 dr.text((i*1008+28,14),name,font=f,fill='#f1f6f0')
 for k in range(5):a.paste(Image.open(f'compare/{i}/{k}.png'),(i*1008,62+k*608))
dr.text((a.width-28,14),'Besiege LowPoly · xsd',font=f,fill='#b3d8de',anchor='ra')
a.save('compare/result.png')
a.resize((900,1390),Image.Resampling.LANCZOS).save('compare/check.png')
