# clean baseball cap in the coordinates of the full-size head -> build/cap.pkl
from common import CFG, work, out, char
import numpy as np, pickle
from fields import *

J = CFG['cap']
CX = 0.0
CY, A, Bf, Bb, ZT = (J[k] for k in ('centre_y', 'half_width', 'half_front', 'half_back', 'top'))
zr = lambda y: np.interp(y, *J['rim'])


# a: 0 = front (-y), t: 0 rim .. 1 top
def crown(a, t, o=0.0):
    a, t = np.broadcast_arrays(a, t)
    f = (1 - np.clip(t, 0, 1) ** 2.35) ** (1 / 2.05)
    B = np.where(np.cos(a) > 0, Bf, Bb)
    n = 2.15
    k = (np.abs(np.sin(a)) ** n + np.abs(np.cos(a)) ** n) ** (-1 / n)
    x = np.sin(a) * k * (A + o) * f
    y = CY - np.cos(a) * k * (B + o) * f
    z0 = zr(CY - np.cos(a) * k * B)
    z = z0 + (ZT + o - z0) * t
    return np.stack([x, y, z], -1)


n, m = (120, 30)
a = np.arange(n) * 2 * np.pi / n
t = 1 - (1 - np.linspace(0, 1, m)) ** 1.35
t = t[:-1]
g = crown(a[None], t[:, None])
V = np.vstack([g.reshape(-1, 3), [[0, CY, ZT]]])
m = len(t)
F = [
    [j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i] for j in range(m - 1) for i in range(n)
] + [[(m - 1) * n + i, (m - 1) * n + (i + 1) % n, m * n] for i in range(n)]
# opening above the strap
z = V[:, 2] - zr(V[:, 1])
full = (V.copy(), F)
f = np.where(
    V[:, 1] > 0.03,
    (np.sqrt((V[:, 0] / 0.047) ** 2 + (np.maximum(z - 0.021, (z - 0.021) * 1.0) / 0.046) ** 2) - 1) * 0.045,
    1.0,
)
f = np.where((V[:, 1] > 0.03) & (z < 0.021), np.maximum(f, 0.021 - z), f)
V, F = isocut(V, F, f)
# brim
U = 61
s = np.linspace(-1, 1, U)
az = s * np.radians(68)
r0 = crown(az, 0 * az)
L = J['brim'] * (1 - np.abs(s) ** 2.6) ** 0.62 + 0.001
W = np.array([0, 0.12, 0.3, 0.5, 0.7, 0.86, 0.95, 1.0])


def brim(w, d=0):
    return np.stack(
        [
            r0[:, 0] * (1 + 0.03 * w),
            r0[:, 1] - L * w,
            r0[:, 2] - 0.01 * w - 1.75 * r0[:, 0] ** 2 * np.minimum(1, w * 1.6) * (L / J['brim']) ** 1.3 + d,
        ],
        1,
    )


top = [brim(w, 0.0022 * (1 - (w > 0.97) * 0.4)) for w in W]
bot = [brim(w, -0.0022) for w in W[::-1]]
edge = [brim(1.0) + np.c_[0 * s, -0.0016 * np.cos(az), 0 * s]]
ring = top + edge + bot
R = len(ring)
BV = np.vstack(ring)
BF = [[j * U + i, (j + 1) * U + i, (j + 1) * U + i + 1, j * U + i + 1] for j in range(R - 1) for i in range(U - 1)]
E_ = []
h = lambda P: E_.append(tube(P, 0.0008, 6))
for q in (0, 60, 120, 180, 240, 300):
    tt = np.linspace(0.0 if q != 180 else 0.42, 0.985, 40)
    for d in (-0.0045, 0.0045):
        P = crown(np.radians(q) + 0 * tt, tt, 0.0004)
        P = crown(
            np.arctan2(np.sin(np.radians(q)), np.cos(np.radians(q)))
            + d / np.maximum(np.hypot(P[:, 0], P[:, 1] - CY), 0.012),
            tt,
            0.0004,
        )
        h(P[:-1])
    if 1:
        e = crown(np.radians(q + 30), np.array([0.6]), 0)[0]
        nn = unit(np.array([e[0] / A**2, (e[1] - CY) / Bf**2, (e[2] - 1.52) / 0.15**2]))
        u = unit(np.cross(nn, [0, 0, 1.0]))
        v = np.cross(nn, u)
        an = np.arange(20) * 2 * np.pi / 20
        c = e + (np.outer(np.cos(an), u) + np.outer(np.sin(an), v)) * 0.0036 + nn * 0.0006
        E_.append(tube(np.vstack([c, c[:2]]), 0.0013, 6))
for w in (0.18, 0.32, 0.46):
    P = brim(w, 0.0026)[4:-4]
    h(P)
aa = np.linspace(0, 2 * np.pi, 150)
h(crown(aa, 0 * aa + 0.035, 0.0004))
an = np.arange(28) * 2 * np.pi / 28
B = []
for r, zz in ((0.0135, 0.001), (0.0142, 0.004), (0.0125, 0.0075), (0.0075, 0.0095)):
    B.append(np.stack([r * np.cos(an), CY + r * np.sin(an), 0 * an + ZT + zz - 0.002], 1))
bt = (
    np.vstack(B + [[[0, CY, ZT + 0.0082]]]),
    [
        [j * 28 + i, j * 28 + (i + 1) % 28, (j + 1) * 28 + (i + 1) % 28, (j + 1) * 28 + i]
        for j in range(3)
        for i in range(28)
    ]
    + [[84 + i, 84 + (i + 1) % 28, 112] for i in range(28)],
)
x0 = crown(np.radians(180 - 8), np.array([0.06]), 0.0025)[0]
q = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]]) * [0.0085, 0.0125]
P = np.stack([x0[0] + q[:, 0], 0 * q[:, 0] + x0[1], x0[2] + q[:, 1]], 1)
P = resample(P[:5], 60, True)
mt = tube(np.vstack([P, P[:2]]), 0.0015, 8)
pickle.dump(
    dict(Cap=join((V, F), (BV, BF), bt), CapTrim=join(*E_), CapMetal=mt, nc=len(V), full=full),
    open(work('cap.pkl'), 'wb'),
)
print('cap', len(V), V.min(0).round(3), V.max(0).round(3), 'brim', BV.min(0).round(3))
