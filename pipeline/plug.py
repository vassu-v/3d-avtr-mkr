# optional: close generator pits in raw-head before it is made solid: a small curved disc fitted to the good skin around each pit
from common import CFG, work, out, char
import numpy as np, sys

d = np.load(work('raw-head.npz'))
V, F, C = (d['V'].astype('f8'), d['F'].astype('i8'), d['C'].astype('f8'))
import cv2, look

S = 900
lo = V.min(0)
sc = (S - 20) / np.ptp(V[:, 2])
P = np.stack([(V[:, 0] - lo[0]) * sc + 10, (V[:, 2] - lo[2]) * sc + 10, -V[:, 1]], 1)
Z = np.full((S, S), -1000000000.0)
look.ras(P, F, V * 0, V * 0, S, np.zeros((S, S, 3)), Z, True)
D = np.where(Z < -100000000.0, -9, Z).astype('f4')
pit = cv2.morphologyEx(D, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41))) - D > 0.004
top = V[:, 2].max()
zz = (np.arange(S) - 10) / sc + lo[2]
xx = (np.arange(S) - 10) / sc + lo[0]
pit &= ((zz > top - 0.185) & (zz < top - 0.14))[:, None] & (np.abs(xx) < 0.014)[None]
n, l, st, ce = cv2.connectedComponentsWithStats(pit.astype(np.uint8))
if n < 2 or not CFG['head'].get('close_brow_pit', True):
    print('no pit between the brows')
    raise SystemExit(0)
k = 1 + st[1:, 4].argmax()
x0 = (ce[k, 0] - 10) / sc + lo[0]
z0 = (ce[k, 1] - 10) / sc + lo[2]
r = max(st[k, 2], st[k, 3]) / 2 / sc + 0.001
tip = V[V[:, 2] < top - 0.2]
tip = tip[tip[:, 1].argmin()]
print('pit', x0.round(4), z0.round(4), 'r mm', (r * 1000).round(1), 'nose tip', tip.round(4))
for x0, z0, r in [(x0, z0, r)]:
    q = np.hypot(V[:, 0] - x0, V[:, 2] - z0)
    a = (q > r * 1.02) & (q < r * 2.1)
    front = V[a, 1].min()
    i = np.where(a & (V[:, 1] < front + 0.014))[0]
    A = lambda x, z: np.stack([np.ones_like(x), x, z, x * x, x * z, z * z], -1)
    X, Z = ((V[i, 0] - x0) / r, (V[i, 2] - z0) / r)
    w = np.ones(len(i))
    for _ in range(12):
        c = np.linalg.lstsq(A(X, Z) * w[:, None], V[i, 1] * w, rcond=None)[0]
        e = V[i, 1] - A(X, Z) @ c
        w = 1 / (1 + (e / 0.0008) ** 2)
    rr = np.linspace(0, 1.22, 16)
    th = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    g = np.concatenate(
        [[[0, 0]], np.stack([np.outer(rr[1:], np.cos(th)).ravel(), np.outer(rr[1:], np.sin(th)).ravel()], 1)]
    )
    y = A(g[:, 0], g[:, 1]) @ c - 0.0003
    P = np.stack([x0 + g[:, 0] * r, y, z0 + g[:, 1] * r], 1)
    f = [(0, 1 + (k + 1) % 40, 1 + k) for k in range(40)]
    for n in range(14):
        for k in range(40):
            p, s = (1 + n * 40 + k, 1 + n * 40 + (k + 1) % 40)
            f += [(p, s, p + 40), (s, s + 40, p + 40)]
    F = np.vstack([F, np.array(f) + len(V)])
    V = np.vstack([V, P])
    C = np.vstack([C, np.repeat(np.median(C[i], 0)[None], len(P), 0)])
    print('plug', x0, z0, 'fit mm', (np.average(np.abs(e), weights=w) * 1000).round(2), 'ring', len(i))
np.savez_compressed(work('raw-head.npz'), V=V.astype('f4'), F=F.astype('i4'), C=C.astype('f4'))
