# where the eyes, mouth and brows are on the flat front picture (pixels of work/face-front.png), from character.json
from common import CFG, HEAD_K, on_head
import numpy as np

F = CFG['face']
PX = 0.0002 * HEAD_K
OFF = np.array(F['offset'])
CZ = on_head([0, 0, F['centre_z']])[2]
# pixel -> x,z in metres
w2 = lambda p: np.stack(
    [(np.asarray(p, float)[..., 0] + OFF[0] - 750) * PX, CZ - (np.asarray(p, float)[..., 1] + OFF[1] - 750) * PX], -1
)
EYE = F['eyes']
MOUTH = F['mouth']
BROW = F['brows']
# the areas for cleaning and for the lid picture were drawn round eyes at height 604; they follow the eyes of this face
EYE_Y = int(round(np.vstack([np.array(e, float) + OFF for e in EYE.values()])[:, 1].mean()))
DOWN = max(EYE_Y - 604, -415)
LID_Y0 = 450 + DOWN


def smooth_loop(P, n=96):
    P = np.asarray(P, float)
    Q = np.vstack([P, P[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    R = np.stack([np.interp(t, s, Q[:, k]) for k in (0, 1)], 1)
    for _ in range(6):
        R = (np.roll(R, 1, 0) + 2 * R + np.roll(R, -1, 0)) / 4
    return R
