# Besiege LowPoly | Copyright (c) 2026 xsd | https://github.com/xsdawa123/besiege-lowpoly-public
"""A two-box practice project. Review each stage yourself or with a local AI."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import trimesh

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
from geometry import Scene


def source():
    """Make a single OBJ with a wide base and an offset step, Y up."""
    lines = []
    offset = 1
    for name, size, center in [
        ("base", (4, 1, 2), (0, 0.5, 0)),
        ("step", (2, 0.5, 2), (-1, 1.25, 0)),
    ]:
        box = trimesh.creation.box(extents=size).apply_translation(center)
        lines.append("o " + name)
        for x, y, z in box.vertices:
            lines.append(f"v {x} {y} {z}")
        for a, b, c in box.faces + offset:
            lines.append(f"f {a} {b} {c}")
        offset += len(box.vertices)
    return ("\n".join(lines) + "\n").encode("ascii")


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["observe", "build"])
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    root = args.project.resolve()
    cli = [sys.executable, str(TOOLS / "begin.py")]
    if args.action == "observe":
        root.mkdir(parents=True, exist_ok=False)
        archive = root / "exercise.zip"
        with ZipFile(archive, "x") as z:
            z.writestr("step.obj", source())
        subprocess.run([*cli, "start", root, "--zip", archive], check=True)
        # These two groups and this top-down window apply only to this exercise.
        rows = [
            {"name": "base", "select": {"group": [0]}},
            {"name": "step", "select": {"group": [1]}},
        ]
        write(root / "plan.json", rows)
        write(root / "layers.json", {"body": [0, 1]})
        write(root / "interfaces.json", [{
            "name": "step-edge", "parts": [0, 1], "origin": [-0.5, 0, -0.75],
            "col": [1, 0, 0], "row": [0, 0, 1], "size": [100, 150],
            "step": 0.01, "tolerance": 0.01, "min_span": 0.03,
        }])
        subprocess.run([*cli, "observe", root], check=True)
        print("Review:", root / "source" / "atlas.html")
        return

    info = json.loads((root / "input/input.json").read_text(encoding="utf-8"))
    if info["hash"] != hashlib.sha256(source()).hexdigest():
        parser.error("Use build only with the exercise created by observe.")
    subprocess.run([*cli, "check", root], check=True)
    target = root / "v01"
    target.mkdir(exist_ok=False)
    scene = Scene(root / "input")
    scene.layer = "body"
    plan = root / "plan.json"
    rows = json.loads(plan.read_text(encoding="utf-8-sig"))
    for row in rows:
        # A box is exact here. Never assume that a real part fills its bounds.
        scene.section = row["name"]
        lo, hi = scene.bounds(*row["select"]["group"])
        row["units"] = [f"part_{len(scene.items):03}"]
        scene.box(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    scene.save(target)
    plan.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("Candidate:", target / "all.glb")


if __name__ == "__main__":
    main()
