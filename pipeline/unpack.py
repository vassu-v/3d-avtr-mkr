"""characters/<name>/<name>-shapes.zip (from Colab) -> shapes/, and one picture to compare the tries: work/check-shapes.jpg."""

import glob
import os
import zipfile

import cv2
import numpy as np

import look
from common import CFG, NAME, char, work

found = [f for f in (char(f"{NAME}-shapes.zip"), char(f"to-colab/{NAME}-shapes.zip"), char(f"shapes/{NAME}-shapes.zip")) if os.path.exists(f)]
os.makedirs(char("shapes"), exist_ok=True)
if found:
    with zipfile.ZipFile(found[0]) as z:
        for n in z.namelist():
            if n.endswith(".glb"):
                open(char("shapes/" + os.path.basename(n)), "wb").write(z.read(n))
shapes = sorted(glob.glob(char("shapes/*.glb")))
if not shapes:
    raise SystemExit(f"No shapes yet. Put {NAME}-shapes.zip in characters/{NAME}/")
rows = []
for f in shapes:
    row = np.vstack([look.views(f, 330, clay) for clay in (True, False)])[..., ::-1].copy()
    cv2.putText(row, os.path.basename(f)[:-4], (8, 24), 0, 0.7, (0, 255, 255), 2)
    rows.append(row)
cv2.imwrite(work("check-shapes.jpg"), np.vstack(rows))
print("SHAPES", [os.path.basename(f)[:-4] for f in shapes], "| chosen in character.json:", CFG["shapes"])
