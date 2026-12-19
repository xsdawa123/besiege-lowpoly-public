import sys
sys.path.insert(0,'tools')
from optics import *
from hybridfit.codec import load,dump
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
def image(sc,frames,dest,n,labels):
    w=int(n*1.05);h=int(n*.67)
    page=Image.new('RGB',(len(sc)*w,h*len(frames)+50),'#f4f4ec')
    draw=ImageDraw.Draw(page);font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',int(.04*n))
    for j,s in enumerate(sc):
        draw.text((j*w+w//2,23),labels[j],fill='#28352c',anchor='mm',font=font)
        for i,(b,eye) in enumerate(frames):
            pic=render(s,unit(eye),b,n,sc[0].scale)
            pic.thumbnail((w-4,h-4),Image.Resampling.LANCZOS)
            page.paste(pic,(j*w+(w-pic.width)//2,50+i*h+(h-pic.height)//2))
    page.save(dest,quality=95)
