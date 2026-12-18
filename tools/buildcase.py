# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
import sys
from pathlib import Path
sys.path.insert(0,str(Path('cases').resolve()))
import type10
type10.generate(*sys.argv[1:3])
