# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""Run the IS-3 source case from a private OBJ archive in an empty local directory."""
from pathlib import Path
import argparse, hashlib, json, os, shutil, subprocess, sys
from xml.etree import ElementTree as ET
from collections import Counter
import numpy as np
from bsg.coefficients import OPT18, LIP1010, SEAT1010

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parents[1] / "tools"
INPUT_SHA = "49a6ff88d80dd3948b29be9b465ec91810f01fc0c515e7a19a25207fbb18de48"

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("output", type=Path, help="New directory. Existing directories are never overwritten.")
    args = ap.parse_args()
    if not args.archive.is_file():
        ap.error("Provide a local IS-3 ZIP with a single OBJ")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONUTF8="1", LPBENCH_TOOLS=str(TOOLS), PYTHONPATH=str(TOOLS),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    def run(script, *params, directory=out):
        print("Running", script, flush=True)
        subprocess.run([sys.executable, str(script), *map(str, params)], cwd=directory, env=env, check=True)

    run(TOOLS / "ingest.py", args.archive.resolve(), "input")
    info = json.loads((out/"input/input.json").read_text(encoding="utf8"))
    if info["hash"] != INPUT_SHA:
        raise SystemExit("Different source geometry. Use the generic LPBench workflow with a fresh plan.")
    for name in ("build13.py", "loft17.py", "replan.py", "mesh.py", "window-spec.json"):
        shutil.copyfile(HERE/name, out/name)
    run("replan.py")
    (out/"fit17").mkdir()
    run("build13.py", "fit17/model")
    shutil.copyfile(out/"interfaces.json", out/"fit17/interfaces.json")
    work = out/"bsg"
    work.mkdir()
    for name in ("export17", "prepare", "finish18", "run19", "build20", "panel20", "roof20",
                 "best19", "optimize18", "check20", "shoulders"):
        shutil.copyfile(HERE/"bsg"/(name+".py"), work/(name+".py"))
    for key, values in (("opt18",OPT18), ("lip1010",LIP1010), ("seat1010",SEAT1010)):
        np.save(work/(key+".npy"), values)
    run("prepare.py", "IS-3_150", directory=work)
    run("finish18.py", "IS-3_R2_150", directory=work)
    run("run19.py", "IS-3_150_R3", "1010", "lip1010.npy", directory=work)
    run("build20.py", "IS-3_150_R4", "1010", "seat1010.npy", directory=work)
    run("check20.py", "IS-3_150_R4", directory=work)
    run("shoulders.py", "IS-3_150_R4", directory=work)
    path = work/"IS-3_150_R4.bsg"
    report = json.loads((work/"IS-3_150_R4/roof.json").read_text(encoding="utf8"))["IS-3_150_R4"]
    if any(t[0] >= 0 for t in report["highest_signed_overlap_mm"]):
        raise RuntimeError("Cheek projects above roof")
    shoulders = json.loads((work/"IS-3_150_R4/shoulders.json").read_text(encoding="utf8"))["IS-3_150_R4"]
    if any(t["miss"] or t["deep30"] or t["p95mm"] > 5 for t in shoulders.values()):
        raise RuntimeError("Shoulder regression")
    blocks = ET.parse(path).find("Blocks")
    ids = Counter(int(b.get("id")) for b in blocks)
    if ids != {0:1, 35:1, 7:1, 71:595, 72:595, 73:150} or report["exposed_count"]:
        raise RuntimeError((ids, report))
    if any(float(b.find("Data/*[@key='bmt-thickness']").text) != 10 for b in blocks if b.get("id")=="73"):
        raise RuntimeError("Unexpected skin thickness")
    print("Verified IS-3 R4", path, dict(ids), hashlib.sha256(path.read_bytes()).hexdigest())

if __name__ == "__main__":
    main()
