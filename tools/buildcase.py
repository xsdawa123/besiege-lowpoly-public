import sys
from pathlib import Path
sys.path.insert(0,str(Path('cases').resolve()))
import type10
type10.generate(*sys.argv[1:3])
