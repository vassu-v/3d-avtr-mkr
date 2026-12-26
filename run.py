"""Build a character: python run.py <name> [--from STEP] [--to STEP] [--only STEP] [--list]

<name> is a folder in characters/. Start a new one by copying characters/_template.
Every step stops the run if it fails, and its full output is kept in characters/<name>/work/logs/.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
P = f"{ROOT}/pipeline"

# name, what it does, command. "py" runs in Python, "blender" in Blender; a file name means "open this first".
STEPS = [
    ("cutouts", "drawings -> clean cutouts for the 3D generator", [("py", "cutouts.py", "head"), ("py", "cutouts.py", "tee"), ("py", "cutouts.py", "hoodie")]),
    ("pack", "the Colab notebook and the zip to upload", [("py", "pack.py")]),
    # here the person runs the notebook on Colab and brings back <name>-shapes.zip
    ("unpack", "shapes from Colab, and a picture to compare them", [("py", "unpack.py")]),
    ("fit", "raw shapes -> same scale, on the centre line", [("py", "fit.py"), ("py", "plug.py")]),
    ("solid", "open surfaces -> watertight bodies", [("py", "mk_solid.py", "head", ".0016", "5"), ("py", "mk_solid.py", "tee", ".003", "5"), ("py", "mk_solid.py", "hoodie", ".003", "5")]),
    ("head", "head gets a texture, painted from the drawings", [("blender", None, "uvmesh.py", "@head.npz", "@head-uv.npz", "@head-uv.blend", "#triangles"), ("py", "paint_head.py")]),
    ("prints", "shirt print and cap icon", [("py", "prints.py")]),
    ("clothes", "T-shirt, hoodie, trousers, cap and feet", [("py", "clothes.py"), ("py", "cap.py"), ("py", "feet.py")]),
    ("assemble", "everything together in one Blender file", [("blender", None, "assemble.py")]),
    ("faceshot", "flat face picture, to read eye, brow and mouth positions from", [("blender", "1-assembled.blend", "face_shot.py")]),
    ("face", "eyeballs, lids, a mouth that opens, expressions", [("py", "face_paint.py"), ("blender", "1-assembled.blend", "face.py")]),
    ("rig", "skeleton, skin weights, movements, baked physics", [("blender", "2-face.blend", "rig.py")]),
    ("export", "3D file for other apps", [("blender", "3-rigged.blend", "export.py")]),
    ("viewer", "the web page", [("py", "viewer.py")]),
    ("finish", "tidy Blender file and a picture", [("blender", "3-rigged.blend", "finish.py")]),
]


def blender():
    """BLENDER from the environment, the PATH, or the usual Windows and Mac places."""
    places = [os.environ.get("BLENDER"), shutil.which("blender")]
    places += sorted(glob.glob("C:/Program Files/Blender Foundation/Blender */blender.exe"), reverse=True)
    places += ["/Applications/Blender.app/Contents/MacOS/Blender"]
    for p in places:
        if p and os.path.exists(p):
            return p
    raise SystemExit("Blender not found. Set the environment variable BLENDER to its program file.")


def missing(step, folder):
    """Files a person has to supply for this step and that are not there yet."""
    cfg = json.load(open(f"{folder}/character.json", encoding="utf8"))
    prints = [cfg["clothes"].get("shirt_print"), cfg["cap"].get("icon")]
    needs = {
        "cutouts": [f"drawings/{p}.png" for p in ("head", "tee", "hoodie")],
        "fit": [f"shapes/{f}.glb" for f in cfg["shapes"].values()],
        "prints": [p["drawing"] for p in prints if p],
    }
    return [f for f in needs.get(step, []) if not os.path.exists(f"{folder}/{f}")]


def command(c, work):
    """@ in an argument is the work folder; #triangles is head.triangles from character.json."""
    if c[0] == "py":
        return [sys.executable, f"{P}/{c[1]}", *c[2:]]
    _, file, script, *args = c
    line = [blender(), "-b"] + ([f"{work}/{file}"] if file else [])
    line += ["--python-exit-code", "1", "-P", f"{P}/{script}"]  # without this Blender reports success after a script error
    triangles = str(json.load(open(f"{work}/../character.json", encoding="utf8"))["head"]["triangles"])
    return line + (["--"] + [a.replace("@", work + "/").replace("#triangles", triangles) for a in args] if args else [])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("name", nargs="?")
    a.add_argument("--from", dest="first")
    a.add_argument("--to", dest="last")
    a.add_argument("--only")
    a.add_argument("--list", action="store_true")
    o = a.parse_args()
    names = [s[0] for s in STEPS]
    if o.list or not o.name:
        for n, what, _ in STEPS:
            print(f"{n:10s} {what}")
        return
    if not os.path.exists(f"{ROOT}/characters/{o.name}/character.json"):
        raise SystemExit(f"characters/{o.name}/character.json is missing. Copy characters/_template to characters/{o.name} first.")
    for s in (o.first, o.last, o.only):
        if s and s not in names:
            raise SystemExit(f"No step called {s}. Steps: {', '.join(names)}")
    first, last = (o.only, o.only) if o.only else (o.first or names[0], o.last or names[-1])
    work = f"{ROOT}/characters/{o.name}/work"
    os.makedirs(f"{work}/logs", exist_ok=True)
    env = dict(os.environ, CHARACTER=o.name, PYTHONUTF8="1")
    for n, what, commands in STEPS[names.index(first) : names.index(last) + 1]:
        gone = missing(n, f"{ROOT}/characters/{o.name}")
        if gone:
            raise SystemExit(f"Step {n} needs these files in characters/{o.name}: {', '.join(gone)}. See README.md, Start.")
        t = time.time()
        print(f"{n:10s} {what} ...", flush=True)
        with open(f"{work}/logs/{n}.log", "w", encoding="utf8") as log:
            for c in commands:
                r = subprocess.run(command(c, work), env=env, cwd=P, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace")
                log.write(f"$ {' '.join(c[1:] if c[0] == 'py' else [x or '' for x in c[2:]])}\n{r.stdout}\n")
                log.flush()
                if r.returncode:
                    print("\n".join(r.stdout.splitlines()[-25:]))
                    raise SystemExit(f"Step {n} failed. Full output: characters/{o.name}/work/logs/{n}.log")
        print(f"{'':10s} done in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
