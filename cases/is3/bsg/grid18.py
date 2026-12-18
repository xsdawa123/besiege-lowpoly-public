from PIL import Image
import sys
from pathlib import Path
d=Path(sys.argv[1]);ww=int(sys.argv[2]);hh=ww*3//5;cols=sys.argv[3].split(',');rows=sys.argv[4].split(',')
p=Image.new('RGB',(len(cols)*(ww+2),len(rows)*(hh+2)))
for i,c in enumerate(cols):
 for j,r in enumerate(rows):p.paste(Image.open(d/c/(r+'.png')).resize((ww,hh)),(i*(ww+2),j*(hh+2)))
p.save(d/'grid.png')
