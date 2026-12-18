# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
from pathlib import Path
import sys,hashlib,zipfile,datetime,json
def log(msg):
 with open('续跑记录.md','a',encoding='utf8') as f:f.write('\n- '+datetime.datetime.now().isoformat(timespec='seconds')+' '+msg+'\n')
if __name__=='__main__': log(sys.argv[1])
