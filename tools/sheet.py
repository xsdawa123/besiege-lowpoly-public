# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import sys
d=Path(sys.argv[1]);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',22)
for name,seq in [('front',[1,2,3,4]),('overview',[0,5,6,7,8,9])]:
 canvas=Image.new('RGB',(2520,52+480*len(seq)),(30,44,48));draw=ImageDraw.Draw(canvas)
 for col,(source,text) in enumerate([(Path(sys.argv[2]),'原模'),(Path(sys.argv[3]),'已确认标准'),(d,'本次生成')]):
  draw.text((col*840+22,10),text,font=font,fill='white')
  for row,i in enumerate(seq):canvas.paste(Image.open(source/f'cam{i}.png'),(840*col,52+480*row))
 draw.text((canvas.width-22,10),'Besiege LowPoly · xsd',font=font,fill='#b3d8de',anchor='ra')
 canvas.save(d/(name+'.png'))
 canvas.thumbnail((1190,1040));canvas.save(d/(name+'sm.png'))
