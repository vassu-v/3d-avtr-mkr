"""finished/my-character.glb + viewer/ -> finished/my-character.html, one page that works without internet.

Needs `npm install` once inside viewer/ (three.js and esbuild).
"""

import base64
import gzip
import json
import os
import subprocess
import tempfile

import numpy as np

from common import CFG, ROOT, out, work

SRC = f"{ROOT}/viewer"
esbuild = f"{SRC}/node_modules/esbuild/bin/esbuild"
if not os.path.exists(esbuild):
    raise SystemExit("Run `npm install` in the viewer folder first")


def to_three(v):
    """Blender axes (z up, facing -y) -> three.js axes (y up, facing +z)."""
    return [v[0], v[2], -v[1]]


def page_code():
    """viewer/main.js with this character's physics and lid opening filled in."""
    # the live springs use the same numbers as the ones baked into the movement clips
    physics = {}
    for name, q in CFG["physics"].items():
        row = [q["parent"], q["speed"], q["damping"], q["push"], q["limit"]]
        physics[name] = row + ([to_three(q["outward"])] if "outward" in q else [])
    eyes = np.load(work("eyes.npz"))
    opening = round(float(eyes["L_up"] - eyes["L_dn"]), 3)
    code = open(f"{SRC}/main.js", encoding="utf8").read()
    code = code.replace("__PHYSICS__", json.dumps(physics)).replace("__LID_OPENING__", str(opening))
    return code.replace("__ONE_OUTFIT__", json.dumps(CFG.get("one_outfit")))


def main():
    with tempfile.TemporaryDirectory(dir=SRC) as tmp:
        entry, bundle = f"{tmp}/main.js", f"{tmp}/bundle.js"
        open(entry, "w", encoding="utf8").write(page_code())
        subprocess.run(["node", esbuild, entry, "--bundle", "--minify", "--format=iife", f"--outfile={bundle}"], check=True)
        script = open(bundle, encoding="utf8").read().replace("</script", "<\\/script")

    model = base64.b64encode(gzip.compress(open(out("my-character.glb"), "rb").read(), 9)).decode()
    page = open(f"{SRC}/page.html", encoding="utf8").read().replace("@GLB@", model).replace("@JS@", script)
    open(out("my-character.html"), "w", encoding="utf8").write(page)
    print("VIEWER", round(len(page) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
