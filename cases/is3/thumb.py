from PIL import Image
from pathlib import Path
import sys
p=Path(sys.argv[1])
for n in ['local0','local1','local2','local3','sections','overall']:
 if not (p/(n+'.png')).exists():continue
 a=Image.open(p/(n+'.png'));a.thumbnail((1040,1450));a.save(p/(n+'s.png'))
