# all clothes from smooth fields -> work/clothes.pkl (part name -> vertices, faces), fields.npz (for the skin weights), pocket.npz
# lengths are metres on a 1.66 m body; the scanned body only gives the outline, every edge and detail is built here
from common import CFG, work, out, char
import sys, pickle, numpy as np
from fields import *
import fields as garb
from scipy import ndimage as nd

OUT = {}
GX = 0.42 + 0.004 * max(0, int(np.ceil((abs(W[0]) + 0.042 - 0.42) / 0.004)))  # long arms need a wider box, or the cuffs are cut off
g = G([-GX, -0.24, 0.7], [GX, 0.24, 1.4])
X, Y, Z = (g.X, g.Y, g.Z)
aX = np.abs(X)
s, r = g.arm()
HEM = CFG['clothes']['hem']
# ---- T-shirt
sd = g.scan('tee', 2.5)
sd = g.zclamp(sd, 0.845, 1.4)
flare = 0.006 * ss(0.9, 0.8, Z)
tor = smax(sd - flare, aX - (0.158 + 0.022 * ss(1.0, 0.94, Z) - 0.012 * ss(1.17, 1.1, Z)), 0.035)
R = np.interp(s, [0.28, 0.3, 0.34, 0.38, 0.42, 0.46], [0.0535, 0.053, 0.05, 0.0455, 0.038, 0.028])
slv = np.maximum(r - R, 0.25 - s)
slv = np.maximum(slv, s - 0.47)
dT = smax(smin(tor, slv, 0.022 + 0.03 * ss(1.12, 1.22, Z)), Z - 1.3, 0.01)
dT = nd.gaussian_filter(dT, 1.5)


def neckf(P, rx=0.076, ry=0.074, cy=-0.004, tilt=0):
    return np.where(P[:, 2] > 1.16, (np.sqrt((P[:, 0] / rx) ** 2 + ((P[:, 1] - cy) / ry) ** 2) - 1) * rx, 1.0)


def armco(P):
    q = np.stack([np.abs(P[:, 0]) - S[0], P[:, 1] - S[1], P[:, 2] - S[2]], 1)
    t = q @ AX
    return (AL - t, np.linalg.norm(q - t[:, None] * AX, axis=1))


V, Q = g.mesh(dT)
Q = [list(map(int, q)) for q in Q]
V, Q = isocut(V, Q, V[:, 2] - HEM - 0.004)
a, _ = armco(V)
V, Q = isocut(V, Q, np.where((np.abs(V[:, 0]) > 0.165) & (V[:, 2] > 0.94), a - 0.286 - 0.004, 1.0))
V, Q = isocut(V, Q, neckf(V))
OUT['Tee'] = (V, Q)
L = loops(Q)
print('tee', len(V), [len(l) for l in L])


def band(f, V, l, D, prof, n=160, sm=3, ribs=0, amp=0):
    P = resample(V[l], n, True, sm)
    N = g.nrm(f, P)
    N = nd.gaussian_filter1d(N, 3, axis=0, mode='wrap')
    D = D(P, N)
    return sweep(P, N, D, prof, ribs, amp)


HP = [
    (-0.006, 0.001, 0),
    (-0.0045, 0.0022, 0),
    (0.012, 0.002, 0),
    (0.0145, 0.001, 0),
    (0.0145, -0.0015, 0),
    (-0.006, -0.0025, 0),
    (-0.0075, -0.0008, 0),
]
B = []
for l in L:
    c = V[l].mean(0)
    if c[2] < 0.9:
        B.append(band(dT, V, l, lambda P, N: np.tile([0, 0, 1.0], (len(P), 1)), HP, 200))
    else:
        if abs(c[0]) > 0.1:
            B.append(band(dT, V, l, lambda P, N: np.tile(-AX * [np.sign(c[0]), 1, 1], (len(P), 1)), HP, 96))
        else:
            # collar rib
            if len(l) > 20:

                def D(P, N):
                    T = unit(np.roll(P, -2, 0) - np.roll(P, 2, 0))
                    d = np.cross(N, T)
                    d *= np.sign((d * [0, 0, 1]).sum(1).mean())
                    return unit(d * 0.55 + np.array([0, 0, 0.75]))

                B.append(
                    band(
                        dT,
                        V,
                        l,
                        D,
                        [
                            (-0.004, 0.0006, 0),
                            (-0.002, 0.0026, 0),
                            (0.006, 0.0034, 0),
                            (0.013, 0.003, 0),
                            (0.0165, 0.0008, 0),
                            (0.0165, -0.0014, 0),
                            (0.013, -0.003, 0),
                            (-0.003, -0.003, 0),
                        ],
                        160,
                    )
                )
OUT['TeeTrim'] = join(*B)
# ---- trousers
g = garb_g = G([-0.3, -0.24, 0.08], [0.3, 0.24, 0.9])
X, Y, Z = (g.X, g.Y, g.Z)
aX = np.abs(X)
sp = g.scan('tee', 3.0)
hip = g.zclamp(sp, 0.6, 0.735)
d = np.load(work('tee.npz'))['V'].astype(float)
zl = np.arange(0.1, 0.62, 0.01)
th = np.arange(48) * 2 * np.pi / 48
prof = []
cen = []
for z in zl:
    q = d[(np.abs(d[:, 2] - z) < 0.005) & (np.abs(d[:, 0]) < 0.3)]
    q = np.c_[np.abs(q[:, 0]), q[:, 1]]
    c = (np.percentile(q, 1, axis=0) + np.percentile(q, 99, axis=0)) / 2
    cen.append(c)
    prof.append(q)
cen = nd.gaussian_filter1d(nd.median_filter(np.array(cen), (5, 1), mode='nearest'), 4, axis=0, mode='nearest')
rad = []
for c, q in zip(cen, prof):
    v = q - c
    a = np.arctan2(v[:, 1], v[:, 0]) % (2 * np.pi)
    rho = np.linalg.norm(v, axis=1)
    b = (a / (2 * np.pi) * 48).astype(int) % 48
    m = np.array([np.percentile(rho[b == k], 85) if (b == k).any() else np.nan for k in range(48)])
    m = np.where(np.isnan(m), np.nanmean(m), m)
    rad.append(m)
rad = nd.median_filter(np.array(rad), (9, 3), mode='nearest')
f = np.fft.rfft(rad, axis=1)
f[:, 5:] = 0
rad = nd.gaussian_filter1d(np.fft.irfft(f, 48, axis=1), 4, axis=0, mode='nearest')
print('leg r', rad[[0, 10, 25, 45]].min(1).round(3), rad[[0, 10, 25, 45]].max(1).round(3), cen[[0, 20, 45]].round(3))
k = np.clip((Z - zl[0]) / 0.01, 0, len(zl) - 1)
cx = np.interp(k, range(len(zl)), cen[:, 0])
cy = np.interp(k, range(len(zl)), cen[:, 1])
v0, v1 = (aX - cx, Y - cy)
a = np.arctan2(v1, v0) % (2 * np.pi) / (2 * np.pi) * 48
rl = nd.map_coordinates(np.c_[rad, rad[:, :1]], [k, a], order=1)
an_ = np.arctan2(v1, v0)
fl = 0.0024 * (0.5 + 0.5 * np.sin(an_ * 2 + 1.1 * np.sign(X))) * np.sin(
    1.4 * np.sin(an_) + (Z + 0.35 * v0 * np.sign(v1)) * 2 * np.pi / 0.06
) * ss(0.3, 0.17, Z) * ss(0.115, 0.15, Z) + 0.0022 * np.exp(-(((Z - 0.36) / 0.05) ** 2)) * np.sin(
    (Z - 0.4 * v0) * 2 * np.pi / 0.055
) * ss(
    0.02, -0.04, v1
)
leg = (np.hypot(v0, v1) - rl - fl - 0.004 * np.exp(-(((Z - 0.145) / 0.025) ** 2)) + 0.014 * ss(0.135, 0.105, Z)) * 0.95
leg = leg + 0.05 * ss(0.5, 0.68, Z) ** 1.5
leg = np.maximum(leg, Z - 0.68)
gt = garb.G([-GX, -0.24, 0.7], [GX, 0.24, 1.4])
pts = np.stack([X, Y, np.maximum(Z, HEM + 0.03)], -1).reshape(-1, 3)
tee = gt.at(dT, pts).reshape(X.shape)
dP = smin(leg, smax(hip, 0.585 - Z, 0.02), 0.06)
dP = nd.gaussian_filter1d(dP, 5, axis=2) * ss(0.5, 0.58, Z) + dP * (1 - ss(0.5, 0.58, Z)) + 0.021 * ss(0.6, 0.84, Z)
dP = nd.gaussian_filter(dP, 1.4)
V, Q = g.mesh(dP, 0.0065)
Q = [list(map(int, q)) for q in Q]
V, Q = isocut(V, Q, 0.845 - V[:, 2])
V, Q = isocut(V, Q, V[:, 2] - 0.106)
OUT['Trousers'] = (V, Q)
L = loops(Q)
print('trousers', len(V), [len(l) for l in L])
B = []
for l in L:
    c = V[l].mean(0)
    if c[2] < 0.2:
        B.append(
            band(
                dP,
                V,
                l,
                lambda P, N: np.tile([0, 0, 1.0], (len(P), 1)),
                [
                    (-0.007, -0.002, 0),
                    (-0.004, 0.0016, 0),
                    (0.01, 0.0016, 0),
                    (0.012, 0.0006, 0),
                    (0.01, -0.004, 0),
                    (0.01, -0.01, 0),
                    (-0.004, -0.01, 0),
                ],
                120,
            )
        )
OUT['TrouserTrim'] = join(*B)
SR = []
# white side stripe, a thin ribbon on the outer-front of the cloth
for sg in (1, -1):
    nz = 160
    z = np.linspace(0.112, 0.835, nz)
    yc = np.interp(z, zl, cen[:, 1])
    yc = nd.gaussian_filter1d(
        np.where(z > 0.6, np.interp(z, [0.6, 0.84], [np.interp(0.6, zl, cen[:, 1]), -0.018]), yc), 6, mode='nearest'
    ) - (0.012 + 0.012 * ss(0.16, 0.34, z))
    w = np.array([-0.011, -0.010, -0.004, 0.004, 0.010, 0.011])
    hh = np.array([-0.002, 0.0026, 0.0029, 0.0029, 0.0026, -0.002])
    Yg = yc[:, None] + w
    Zg = np.repeat(z[:, None], 6, 1)
    x = np.arange(0.3, 0.05, -0.002)
    P = np.stack(
        [np.repeat(x[None], nz * 6, 0), np.repeat(Yg.reshape(-1, 1), len(x), 1), np.repeat(Zg.reshape(-1, 1), len(x), 1)],
        -1,
    )
    v = g.at(dP, P.reshape(-1, 3)).reshape(nz * 6, -1)
    hit = (v < 0).any(1)
    j = np.maximum((v < 0).argmax(1), 1)
    i = np.arange(nz * 6)
    xx = np.where(hit, x[j - 1] - 0.002 * v[i, j - 1] / np.maximum(v[i, j - 1] - v[i, j], 1e-09), np.nan)
    xx = xx.reshape(nz, 6)
    for k_ in range(6):
        m_ = np.isfinite(xx[:, k_])
        if not m_.all() and m_.any():
            xx[:, k_] = np.interp(np.arange(nz), np.flatnonzero(m_), xx[m_, k_])
    xx = xx.ravel()
    q = np.stack([xx, Yg.ravel(), Zg.ravel()], 1)
    q = q + g.nrm(dP, q) * np.tile(hh, nz)[:, None]
    q[:, 0] *= sg
    F = [[a * 6 + b, a * 6 + b + 1, (a + 1) * 6 + b + 1, (a + 1) * 6 + b] for a in range(nz - 1) for b in range(5)]
    SR.append((q, [f[::-1] for f in F] if sg < 0 else F))
OUT['Stripe'] = join(*SR)
g = gt
X, Y, Z = (g.X, g.Y, g.Z)
aX = np.abs(X)
s, r = g.arm()
# ---- hoodie body
hs = g.scan('hoodie', 3.0)
hz = 0.8
low = g.zclamp(hs, 0.86, 1.12)
low = smax(low, aX - 0.175, 0.02) - 0.004
bl = 0.01 * np.exp(-(((Z - 0.872) / 0.03) ** 2))
torH = (
    smin(
        dT * 0 + smax(sd, aX - (0.158 + 0.022 * ss(1.0, 0.94, Z) - 0.012 * ss(1.17, 1.1, Z)), 0.035) - 0.013,
        smax(low, Z - 1.05, 0.05),
        0.03,
    )
    - bl
)
ph_ = np.arctan2(Y - S[1], (aX - S[0]) * -AX[2] + (Z - S[2]) * AX[0])
fold = 0.002 * ss(0.3, 0.08, s) * np.sin((s + 0.01 * np.sin(ph_ + 0.8)) * 2 * np.pi / 0.047 + 1.3 * np.sin(ph_)) * ss(
    0.02, 0.06, s
) * (0.55 + 0.45 * np.sin(ph_ * 1.0 + 2.2)) + 0.0022 * np.exp(-(((s - 0.17) / 0.035) ** 2)) * np.sin(
    (s + 0.012 * np.cos(ph_)) * 2 * np.pi / 0.034
) * np.clip(
    -np.cos(ph_ - 0.4), 0, 1
)
RH = np.interp(
    s,
    [0, 0.03, 0.04, 0.055, 0.085, 0.13, 0.2, 0.28, 0.34, 0.4, 0.47],
    [0.036, 0.04, 0.05, 0.0555, 0.0565, 0.0565, 0.059, 0.064, 0.0605, 0.053, 0.04],
)
slH = np.maximum(np.maximum(r - RH - fold, 0.012 - s), s - 0.48)
dH = smax(smin(torH, slH, 0.05), Z - 1.312, 0.01)
dH = nd.gaussian_filter(dH, 1.2)
HH = HEM - 0.012
HB = 0.044
pz = garb_g.at(dP, np.stack([X, Y, np.clip(Z, 0.1, 0.8)], -1).reshape(-1, 3)).reshape(X.shape) - 0.0075
hug = ss(HH + HB + 0.04, HH + HB * 0.55, Z) * ss(0.26, 0.215, aX)
hug = np.where((aX > 0.19) & (s < 0.42) & (r < 0.075), 0, hug)
dH = dH * (1 - hug) + np.minimum(pz, 0.06) * hug
dH = nd.gaussian_filter(dH, 1.0)
ZT = CFG['clothes']['zip_top']
VW = CFG['clothes'].get('zip_width', 0.62)


def vopen(P):
    return np.where(
        (P[:, 1] < -0.02) & (P[:, 2] > ZT - 0.02), np.maximum(np.abs(P[:, 0]) - (P[:, 2] - ZT) * VW, -0.05), 0.05
    )


V, Q = g.mesh(dH)
Q = [list(map(int, q)) for q in Q]
V, Q = isocut(V, Q, V[:, 2] - HH - HB + 0.003)
a, _ = armco(V)
V, Q = isocut(V, Q, np.where(np.abs(V[:, 0]) > 0.24, a - 0.028, 1.0))
V, Q = isocut(V, Q, np.minimum(neckf(V, 0.09, 0.088), vopen(V)))
OUT['Hoodie'] = (V, Q)
L = loops(Q)
print('hoodie', len(V), [len(l) for l in L])
B = []
for l in L:
    c = V[l].mean(0)
    if abs(c[0]) < 0.1 and c[2] < 0.9:
        B.append(
            band(
                dH,
                V,
                l,
                lambda P, N: np.tile([0, 0, -1.0], (len(P), 1)),
                [
                    (-0.006, -0.003, 0),
                    (-0.002, 0.0014, 0.3),
                    (0.006, 0.0012, 1),
                    (0.02, 0.0004, 1),
                    (0.036, -0.0004, 1),
                    (0.0425, -0.0014, 0.6),
                    (0.0445, -0.0032, 0),
                    (0.04, -0.0052, 0),
                    (-0.004, -0.006, 0),
                ],
                360,
                ribs=1,
                amp=0.0011,
            )
        )
OUT['Rib'] = join(*B)
LN = []


def toward(f, G_, P, d, n=40):
    P = P.copy()
    for _ in range(n):
        P = P - np.clip(G_.at(f, P) - d, -0.004, 0.004)[:, None] * G_.nrm(f, P)
    return P


for l in L:
    c = V[l].mean(0)
    P = resample(V[l], 240, True, 1)
    if c[2] < 0.9 and abs(c[0]) < 0.1:
        a_ = P + [0, 0, -0.034]
        b_ = toward(dP, garb_g, a_, -0.002)
    else:
        if c[2] > 1.1:
            a_ = P - g.nrm(dH, P) * 0.0008
            b_ = toward(dT, g, a_, -0.0015)
        else:
            continue
    m_ = (a_ + b_) / 2
    LN.append(
        (
            np.vstack([a_, m_, b_]),
            [
                [j * 240 + i, j * 240 + (i + 1) % 240, (j + 1) * 240 + (i + 1) % 240, (j + 1) * 240 + i]
                for j in range(2)
                for i in range(240)
            ],
        )
    )
OUT['Lining'] = join(*LN)
print('lining widths mm', [round(float(np.linalg.norm(v[:240] - v[-240:], axis=1).max() * 1000), 1) for (v, _) in LN])
for sg, nm in ((1, 'L'), (-1, 'R')):
    ax = AX * [sg, 1, 1]
    w = W * [sg, 1, 1]
    e1 = unit(np.array([0, 1.0, 0]) - ax * ax[1])
    e2 = np.cross(ax, e1)
    an = np.arange(132) * 2 * np.pi / 132
    N = np.outer(np.cos(an), e1) + np.outer(np.sin(an), e2)
    P = np.tile(w, (132, 1))
    OUT['Cuff' + nm] = sweep(
        P,
        N,
        np.tile(ax, (132, 1)),
        [
            (-0.036, 0.034, 0),
            (-0.033, 0.0415, 0),
            (-0.028, 0.043, 0.4),
            (-0.018, 0.0405, 1),
            (-0.002, 0.0365, 1),
            (0.01, 0.0338, 1),
            (0.0155, 0.0322, 0.5),
            (0.0165, 0.0304, 0),
            (0.012, 0.0287, 0),
            (-0.03, 0.03, 0),
        ],
        1,
        0.001,
    )
# ---- folded hood
U = smax(hs, 1.15 + 0.1 * ss(0.06, -0.02, Y) - Z, 0.02)
U = smax(U, -(Y + 0.03), 0.02)
U = smax(U, aX - 0.158, 0.02)
cv = np.array(
    [
        [0.014, -0.118, 1.166],
        [0.03, -0.11, 1.192],
        [0.055, -0.094, 1.226],
        [0.084, -0.066, 1.262],
        [0.106, -0.026, 1.288],
        [0.108, 0.022, 1.298],
        [0.085, 0.066, 1.3],
        [0.045, 0.094, 1.298],
        [0, 0.103, 1.296],
    ]
)
rr = np.array([0.01, 0.015, 0.019, 0.022, 0.024, 0.025, 0.026, 0.027, 0.028])
i = np.linspace(0, 8, 60)
C = np.stack([nd.map_coordinates(cv[:, k], [i], order=3) for k in range(3)], 1)
C = nd.gaussian_filter1d(C, 2, axis=0, mode='nearest')
rc = np.interp(i, range(9), rr)
sub = np.argwhere((Z > 1.1) & (Z < 1.385) & (aX < 0.2))
P = np.stack([aX, Y, Z], -1)[tuple(sub.T)]
best = np.full(len(P), 9.0)
for p, q in zip(C, rc):
    best = np.minimum(best, np.linalg.norm((P - p) * [1, 1, 0.92], axis=1) - q)
roll = np.full(X.shape, 0.1)
roll[tuple(sub.T)] = best
hd = smin(roll, U, 0.022)
fun = (
    np.sqrt(
        (X / (0.07 + 0.45 * np.clip(Z - 1.27, -0.05, 0.08))) ** 2
        + ((Y + 0.004) / (0.072 + 0.45 * np.clip(Z - 1.27, -0.05, 0.08))) ** 2
    )
    - 1
) * 0.072
vv = np.where(Y < -0.02, aX - np.clip(Z - ZT - 0.004, 0, 1) * VW, 0.05)
hd = smax(hd, -np.minimum(fun, vv), 0.01)
hd = nd.gaussian_filter(hd, 1.3)
V, Q = g.mesh(hd, 0.0055)
OUT['HoodDown'] = (V, [list(map(int, q)) for q in Q])
print('hood', len(V), V.min(0).round(3), V.max(0).round(3))


# ---- hoodie details, laid on the surface
# point on the front of the body at x,z
def front(f, x, z, off=0.0):
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
    y = np.arange(-0.235, 0, 0.002)
    P = np.stack(
        [np.repeat(x.ravel()[:, None], len(y), 1), np.tile(y, (x.size, 1)), np.repeat(z.ravel()[:, None], len(y), 1)],
        -1,
    )
    v = g.at(f, P.reshape(-1, 3)).reshape(-1, len(y))
    j = (v < 0).argmax(1)
    j = np.maximum(j, 1)
    k = np.arange(len(j))
    a, b = (v[k, j - 1], v[k, j])
    yy = y[j - 1] + 0.002 * a / np.maximum(a - b, 1e-09)
    q = np.stack([x.ravel(), yy, z.ravel()], 1)
    return q + g.nrm(f, q) * off


band_y = lambda z: np.where(z < HH + HB, -0.001, 0.0)


# raised patch from a grid of x,z, with rounded rim going into the cloth
def strip(xs, zs, off, edge=0.0025):
    n, m = xs.shape
    P = front(dH, xs, zs, off).reshape(n, m, 3)
    q = front(dH, xs, zs, -0.002).reshape(n, m, 3)
    rim = np.zeros((n, m), bool)
    rim[0] = rim[-1] = 1
    rim[:, 0] = rim[:, -1] = 1
    P[rim] = q[rim]
    V = P.reshape(-1, 3)
    F = [[i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1] for i in range(n - 1) for j in range(m - 1)]
    return (V, F)


PK = []
ST = []
# kangaroo pocket halves
for sg in (1, -1):
    z0, z1 = (HH + HB + 0.006, 0.985)
    t = np.linspace(0, 1, 34)
    tt = np.r_[0, 0.02, 0.05, np.linspace(0.09, 0.91, 30), 0.95, 0.98, 1]
    z = z0 + (z1 - z0) * tt
    wd = np.where(z > z1 - 0.012, 0.088, 0) + 0.0
    q = np.clip((z1 - z) / (z1 - z0), 0, 1)
    edge = 0.084 + 0.046 * q**0.62 * (1 - 0 * q)
    edge = np.where(
        q > 0.8, edge.max() * 0 + np.interp(q, [0.8, 1], [0.084 + 0.046 * 0.8**0.62, 0.084 + 0.046 * 0.8**0.62]), edge
    )
    u = np.r_[0, 0.025, 0.06, np.linspace(0.1, 0.9, 22), 0.94, 0.975, 1]
    xs = 0.0095 + (edge[:, None] - 0.0095) * u[None]
    zs = np.repeat(z[:, None], len(u), 1)
    v, f = strip(sg * xs, zs, 0.0026)
    if sg < 0:
        f = [k[::-1] for k in f]
    PK.append((v, f))
    e = np.stack([edge - 0.006, z], 1)[2:-2]
    e = np.vstack([e, [[x, z1 - 0.006] for x in np.linspace(0.078, 0.012, 16)]])
    l = front(dH, sg * e[:, 0], e[:, 1], 0.0029)
    l = resample(l, 120, False, 1.5)
    ST.append(tube(l, 0.0008, 6))
OUT['Pocket'] = join(*PK, *ST)
PZ0, PZ1 = (HH + HB + 0.006, 0.985)
e0 = front(dH, 0.114, 0.916, 0)[0]
e1 = front(dH, 0.036, 0.884, 0)[0]
en = g.nrm(dH, ((e0 + e1) / 2)[None])[0]


# displacement of pocket cloth and its stitches
def lift(P):
    x, z = (np.abs(P[:, 0]), P[:, 2])
    a = np.array([e0[0] + 0.02, e0[2] + 0.008])
    b = np.array([e1[0] + 0.01, e1[2]])
    ab = b - a
    q = np.c_[x, z]
    t = np.clip((q - a) @ ab / (ab @ ab), 0, 1)
    d = np.linalg.norm(q - a - t[:, None] * ab, axis=1)
    am = 0.037 * np.clip(1 - (d / 0.078) ** 2, 0, 1) ** 0.75 * (1 - 0.38 * t)
    am *= ss(0.0, 0.022, PZ1 + 0.001 - z) * ss(-0.001, 0.018, z - PZ0) * ss(0.01, 0.03, x)
    return g.nrm(dH, P) * am[:, None]


np.savez(work('pocket.npz'), e0=e0, e1=e1, n=en, PocketLift=lift(OUT['Pocket'][0]))
z = np.linspace(HH + 0.001, ZT, 90)
off = np.where(z < HH + HB, 0.0005, 0.0022)
P = front(dH, 0 * z, z, 0)
P[z < HH + HB + 0.002, 1] = (
    np.interp(z[z < HH + HB + 0.002], z[z > HH + HB + 0.002][:2], P[z > HH + HB + 0.002][:2, 1]) + 0.0
)
P = nd.gaussian_filter1d(P, 2, axis=0, mode='nearest')
wx = np.array([-0.0085, -0.0075, -0.004, 0.004, 0.0075, 0.0085])
dy = np.array([0.004, -0.003, -0.0036, -0.0036, -0.003, 0.004])
V = (P[:, None] + np.stack([wx, dy, 0 * wx], 1)[None]).reshape(-1, 3)
TT = [q.astype('f4') for q in (tor, slv, torH, slH)]
OUT['ZipTape'] = (
    V,
    [[i * 6 + j, i * 6 + j + 1, (i + 1) * 6 + j + 1, (i + 1) * 6 + j] for i in range(89) for j in range(5)],
)


def box(c, d, R=np.eye(3)):
    k = np.array([[a, b, e] for a in (-1, 1) for b in (-1, 1) for e in (-1, 1)]) * np.array(d) / 2
    return (k @ R.T + c, [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])


T = []
zt = np.arange(HH + 0.004, ZT - 0.004, 0.004)
Pz = np.stack([np.interp(zt, P[:, 2], P[:, k]) for k in range(3)], 1)
for i, p in enumerate(Pz):
    T.append(box(p + [(-1) ** i * 0.0009, -0.0042, 0], (0.0052, 0.0022, 0.0024)))
sl = np.stack([np.interp(ZT - 0.004, P[:, 2], P[:, k]) for k in range(3)])
T.append(box(sl + [0, -0.006, 0.0], (0.0125, 0.006, 0.016)))
T.append(box(sl + [0, -0.0098, 0.002], (0.004, 0.003, 0.009)))
pull = [box(sl + [x, -0.0105, -0.02], (0.0024, 0.0024, 0.024)) for x in (-0.0036, 0.0036)] + [
    box(sl + [0, -0.0105, z_], (0.0096, 0.0024, q)) for (z_, q) in ((-0.009, 0.004), (-0.031, 0.005), (-0.019, 0.0022))
]
T += pull
# teeth up both sides of the open neck
for sg in (1, -1):
    zz = np.arange(ZT + 0.006, ZT + 0.04, 0.0042)
    q = front(dH, sg * ((zz - ZT) * VW + 0.0015), zz, 0.0022)
    T += [box(p, (0.0034, 0.0022, 0.0024)) for p in q]
OUT['Metal'] = join(*T)
DS = []
MT = []
# drawstrings
for sg in (1, -1):
    z = np.linspace(1.232, 1.088, 40)
    x = 0.066 + 0.004 * np.sin(np.linspace(0, 2.6, 40))
    q = front(dH, sg * x, z, 0.0052)
    q = np.vstack([[q[0] + [0, 0.01, 0.01]], q])
    q = nd.gaussian_filter1d(q, 1.2, axis=0, mode='nearest')
    DS.append(tube(q, 0.0036, 10))
    e = q[-1]
    MT.append(
        tube(
            np.array([[e[0], e[1], e[2] + 0.004 + d] for d in (0, -0.001, -0.026, -0.0275)]),
            np.array([0.0034, 0.0048, 0.0048, 0.0034]),
            14,
        )
    )
OUT['Strings'] = join(*DS)
_q = OUT['Strings'][0]
_l = np.where(_q[:, 2:3] < 0.995, lift(_q), 0)
_d = dict(np.load(work('pocket.npz')))
np.savez(work('pocket.npz'), **_d, StringsLift=_l)
OUT['Metal'] = join(OUT['Metal'], *MT)
pickle.dump(OUT, open(work('clothes.pkl'), 'wb'))
np.savez_compressed(
    work('fields.npz'),
    dT=dT.astype('f4'),
    dH=dH.astype('f4'),
    dP=dP.astype('f4'),
    tT=TT[0],
    sT=TT[1],
    tH=TT[2],
    sH=TT[3],
    lo=g.lo.astype('f4'),
)
