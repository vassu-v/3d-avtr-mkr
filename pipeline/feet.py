# bare feet as a smooth field: heel, arch, instep, ankle knobs, five toes with nails -> build/feet.pkl
from common import CFG, work, out, char
import numpy as np, pickle
from fields import *
from scipy import ndimage as nd
import fields

fields.h = h = 0.0022
# D forward, Lx outwards (little toe side)
_a, _t = (np.array(CFG['legs'][k][:2], float) for k in ('ankle', 'toe'))
AN = _a
D = unit(_t - _a)
Lx = np.array([-D[1], D[0]])
# local: x outwards, y forward from the ankle, z up (metres)
g = G([-0.075, -0.08, -0.006], [0.075, 0.185, 0.15])
X, Y, Z = (g.X, g.Y, g.Z)
P = np.stack([X, Y, Z], -1).reshape(-1, 3)


def cone(a, b, ra, rb, s=(1, 1, 1)):
    s = np.array(s)
    a = np.array(a) * s
    b = np.array(b) * s
    q = P * s - a
    ab = b - a
    t = np.clip(q @ ab / (ab @ ab), 0, 1)
    return np.linalg.norm(q - t[:, None] * ab, axis=1) - (ra + (rb - ra) * t)


def ell(c, r):
    q = P - np.array(c)
    k0 = np.linalg.norm(q / r, axis=1)
    return k0 * (k0 - 1) / np.maximum(np.linalg.norm(q / np.array(r) ** 2, axis=1), 1e-09)


# heel
b = ell((0.001, -0.038, 0.03), (0.029, 0.03, 0.032))
for d, k in (
    (cone((0.002, -0.03, 0.026), (0.012, 0.075, 0.02), 0.026, 0.02, (1, 1, 1.05)), 0.02),
    (cone((-0.002, -0.01, 0.044), (-0.012, 0.085, 0.026), 0.027, 0.021), 0.03),
    (ell((-0.021, 0.092, 0.021), (0.026, 0.03, 0.021)), 0.025),
    (ell((0.018, 0.08, 0.018), (0.025, 0.036, 0.018)), 0.025),
    (ell((0.0, 0.098, 0.02), (0.036, 0.022, 0.018)), 0.02),
    (cone((0, -0.012, 0.05), (0, -0.012, 0.17), 0.034, 0.037, (1, 0.92, 1)), 0.03),
    (ell((-0.031, -0.006, 0.074), (0.01, 0.012, 0.013)), 0.016),
    (ell((0.032, -0.014, 0.066), (0.01, 0.012, 0.013)), 0.016),
):
    b = smin(b, d, k)
# arch on the inner side
b = smax(b, -ell((-0.036, 0.03, 0.0), (0.02, 0.04, 0.016)), 0.018)
T = [
    ((-0.026, 0.105, 0.018), (-0.029, 0.134, 0.0165), (-0.03, 0.158, 0.0135), 0.015, 0.0142, 0.0135),
    ((-0.0045, 0.11, 0.018), (-0.0035, 0.137, 0.0185), (-0.003, 0.157, 0.0105), 0.0102, 0.0094, 0.0095),
    ((0.012, 0.106, 0.0165), (0.014, 0.13, 0.0175), (0.0152, 0.147, 0.01), 0.0098, 0.009, 0.0091),
    ((0.027, 0.098, 0.015), (0.03, 0.119, 0.016), (0.0318, 0.134, 0.0095), 0.0094, 0.0086, 0.0087),
    ((0.04, 0.086, 0.0135), (0.044, 0.105, 0.014), (0.0462, 0.117, 0.009), 0.009, 0.0084, 0.0084),
]
toes = None
one = []
for a, m, t, ra, rm, rt in T:
    d = np.minimum(cone(a, m, ra, rm), cone(m, t, rm * 0.96, rt))
    d = smin(d, ell(np.array(t) + [0, 0.0005, -0.0005], (rt * 1.05, rt * 1.12, rt * 0.98)), 0.004)
    one.append(d)
    toes = d if toes is None else smin(toes, d, 0.0022)
f = smin(b, toes, 0.012)
f = smax(f, 0.0015 - P[:, 2], 0.006).reshape(X.shape)
f = nd.gaussian_filter(f, 0.6)
v, Q = g.mesh(f, 0.0042, 10)
Q = [list(map(int, q)) for q in Q]
v, Q = isocut(v, Q, 0.142 - v[:, 2])
NV = []
# nails: domed patches on the top of each toe tip
for i, (a, m, t, ra, rm, rt) in enumerate(T):
    ax = unit(np.array(t) - np.array(m))
    fw = unit(ax * [1, 1, 0])
    sd = np.cross(fw, [0, 0, 1.0])
    w = rt * (0.8 if i == 0 else 0.72)
    l = rt * (0.86 if i == 0 else 0.74)
    c = np.array(t) + fw * rt * (-0.1 if i == 0 else 0.06)
    n = 13
    u = np.linspace(-1, 1, n)
    A, B = np.meshgrid(u, u)
    ab = np.stack([A * np.sqrt(1 - B * B / 2.6), B * np.sqrt(1 - A * A / 2.6)], -1).reshape(-1, 2)
    q = c + np.outer(ab[:, 0] * w, sd) + np.outer(ab[:, 1] * l, fw)
    q[:, 2] = 0.05
    for _ in range(60):
        q[:, 2] = np.maximum(q[:, 2] - g.at(f, q) * 0.9, t[2] - 0.25 * rt)
    e = np.abs(np.stack([A, B], -1)).max(-1).ravel()
    q += g.nrm(f, q) * np.where(e > 0.99, -0.0006, np.where(e > 0.8, 0.0006, 0.0011))[:, None]
    NV.append(
        (
            q,
            [
                [j * n + k, j * n + k + 1, (j + 1) * n + k + 1, (j + 1) * n + k]
                for j in range(n - 1)
                for k in range(n - 1)
            ],
        )
    )
nv, nf = join(*NV)


def world(q, sg):
    p = np.c_[AN[0] + q[:, 0] * Lx[0] + q[:, 1] * D[0], AN[1] + q[:, 0] * Lx[1] + q[:, 1] * D[1], q[:, 2]]
    return p * [sg, 1, 1]


det = Lx[0] * D[1] - Lx[1] * D[0]
fl = lambda F, s: [q[::-1] for q in F] if s < 0 else F
z0 = v[:, 2].min()
v[:, 2] -= z0
nv[:, 2] -= z0
pickle.dump(
    dict(
        Feet=join((world(v, 1), fl(Q, det)), (world(v, -1), fl(Q, -det))),
        ToeNails=join((world(nv, 1), fl(nf, det)), (world(nv, -1), fl(nf, -det))),
    ),
    open(work('feet.pkl'), 'wb'),
)
print('feet', len(v), v.min(0).round(3), v.max(0).round(3), 'det', det)
