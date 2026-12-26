# tools for clean clothes: a garment is a smooth distance field (negative inside), turned into an even quad mesh
from common import CFG, work, out, char
import numpy as np
from scipy import ndimage as nd

h = 0.004
S = np.array(CFG['arm']['shoulder'], float)
W = np.array(CFG['arm']['wrist'], float)
AX = (W - S) / np.linalg.norm(W - S)
AL = np.linalg.norm(W - S)
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


def smin(a, b, k):
    q = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - q**3 * k / 6


smax = lambda a, b, k: -smin(-a, -b, k)


# field on a grid, symmetric in x
class G:
    def __init__(s, lo, hi):
        s.lo = np.array(lo, float)
        s.n = np.round((np.array(hi) - lo) / h).astype(int) + 1
        s.X, s.Y, s.Z = np.meshgrid(*[s.lo[k] + h * np.arange(s.n[k]) for k in range(3)], indexing='ij')

    def scan(s, name, sig=2.5):
        import os

        key = work('cache-%s-%s-%s.npy' % (name, sig, 'x'.join(map(str, s.n))))
        if os.path.exists(key):
            return np.load(key)
        d = np.load(work(f'{name}.npz'))
        V = d['V'].astype('f8')
        F = d['F']
        P = np.vstack([V, V[F].mean(1)])
        g = np.zeros(s.n + 2, bool)
        i = np.round((P - s.lo) / h).astype(int)
        ok = ((i >= 0) & (i < s.n)).all(1)
        g[tuple((i[ok] + 1).T)] = 1
        g = nd.binary_closing(g, iterations=2)
        for k in range(g.shape[2]):
            g[:, :, k] = nd.binary_fill_holes(g[:, :, k])
        g = g[1:-1, 1:-1, 1:-1]
        sd = (nd.distance_transform_edt(~g) - nd.distance_transform_edt(g)) * h
        sd = nd.gaussian_filter(sd, sig)
        sd = (sd + sd[::-1]) / 2
        np.save(key, sd)
        return sd

    def zclamp(s, f, z0, z1):
        i = np.clip(np.arange(s.n[2]), round((z0 - s.lo[2]) / h), round((z1 - s.lo[2]) / h))
        return f[:, :, i]

    def at(s, f, P):
        return nd.map_coordinates(f, ((P - s.lo) / h).T, order=1, mode='nearest')

    def nrm(s, f, P, e=0.004):
        g = np.stack([s.at(f, P + np.eye(3)[k] * e) - s.at(f, P - np.eye(3)[k] * e) for k in range(3)], 1)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-09)

    # distance up from the wrist, radius
    def arm(s):
        X = np.abs(s.X)
        q = np.stack([X - S[0], s.Y - S[1], s.Z - S[2]], -1)
        t = q @ AX
        r = np.linalg.norm(q - t[..., None] * AX, axis=-1)
        return (AL - t, r)

    # surface nets on a resampled grid, relaxed on the surface
    def mesh(s, f, step=0.006, relax=12):
        ax = [np.arange(-round(-s.lo[0] / step) * step, s.lo[0] + h * (s.n[0] - 1) + 1e-09, step)] + [
            np.arange(s.lo[k], s.lo[k] + h * (s.n[k] - 1), step) for k in (1, 2)
        ]
        g = np.stack(np.meshgrid(*ax, indexing='ij'), -1)
        sh = g.shape[:3]
        v = s.at(f, g.reshape(-1, 3)).reshape(sh)
        v[v == 0] = 1e-09
        ins = v < 0
        idx = -np.ones(np.array(sh) - 1, int)
        acc = np.zeros(tuple(np.array(sh) - 1) + (3,))
        cnt = np.zeros(np.array(sh) - 1)
        import itertools

        for a in range(3):
            o = [b for b in range(3) if b != a]
            for c in itertools.product((0, 1), repeat=2):
                s0 = [slice(0, -1)] * 3
                for b, k in zip(o, c):
                    s0[b] = slice(k, sh[b] - 1 + k)
                s1 = list(s0)
                s1[a] = slice(1, None)
                v0, v1 = (v[tuple(s0)], v[tuple(s1)])
                m = (v0 < 0) != (v1 < 0)
                t = np.where(m, v0 / np.where(m, v0 - v1, 1), 0)
                acc[m] += ((1 - t)[..., None] * g[tuple(s0)] + t[..., None] * g[tuple(s1)])[m]
                cnt += m
        m = cnt > 0
        idx[m] = np.arange(m.sum())
        V = acc[m] / cnt[m][:, None]
        Q = []
        for a in range(3):
            b, c = ((a + 1) % 3, (a + 2) % 3)
            s0 = [slice(1, -1)] * 3
            s0[a] = slice(0, -1)
            s1 = list(s0)
            s1[a] = slice(1, None)
            v0, v1 = (v[tuple(s0)], v[tuple(s1)])
            e = np.argwhere((v0 < 0) != (v1 < 0))
            sg = v0[tuple(e.T)] < 0
            e[:, b] += 1
            e[:, c] += 1

            def I(db, dc):
                q = e.copy()
                q[:, b] -= db
                q[:, c] -= dc
                return idx[tuple(q.T)]

            q = np.stack([I(1, 1), I(0, 1), I(0, 0), I(1, 0)], 1)
            q[~sg] = q[~sg][:, ::-1]
            Q.append(q)
        Q = np.vstack(Q)
        Q = Q[(Q >= 0).all(1)]
        E = np.unique(np.sort(np.vstack([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]]), 1), axis=0)
        for i in range(relax + 2):
            if i < relax:
                V = V + 0.5 * (avg(V, E) - V)
            V = V - s.at(f, V)[:, None] * s.nrm(f, V) * 0.9
        return (V, Q)


def avg(V, E):
    a = np.zeros_like(V)
    c = np.zeros(len(V))
    np.add.at(a, E[:, 0], V[E[:, 1]])
    np.add.at(a, E[:, 1], V[E[:, 0]])
    np.add.at(c, E[:, 0], 1)
    np.add.at(c, E[:, 1], 1)
    return a / np.maximum(c, 1)[:, None]


# keep f>0, exact edge on f=0; F list of polygons
def isocut(V, F, f, snap=0.0012):
    f = np.where(np.abs(f) < snap, 0, f)
    V = list(map(tuple, V))
    new = {}
    out = []

    def cross(a, b):
        k = (min(a, b), max(a, b))
        if k not in new:
            t = f[k[0]] / (f[k[0]] - f[k[1]])
            p = np.array(V[k[0]]) * (1 - t) + np.array(V[k[1]]) * t
            new[k] = len(V)
            V.append(tuple(p))
        return new[k]

    for q in F:
        v = [f[i] for i in q]
        if min(v) >= 0:
            if max(v) > 0:
                out.append(list(q))
            continue
        if max(v) <= 0:
            continue
        r = []
        for i, a in enumerate(q):
            b = q[(i + 1) % len(q)]
            if f[a] >= 0:
                r.append(a)
            if f[a] * f[b] < 0:
                r.append(cross(a, b))
        if len(r) > 2:
            out.append(r)
    u = sorted({i for q in out for i in q})
    mp = {a: i for (i, a) in enumerate(u)}
    return (np.array(V)[u], [[mp[i] for i in q] for q in out])


# ordered boundary loops
def loops(F):
    d = {}
    for q in F:
        for a, b in zip(q, q[1:] + q[:1]):
            d[a, b] = 1
    nx = {a: b for (a, b) in d if (b, a) not in d}
    L = []
    while nx:
        a, b = nx.popitem()
        l = [a]
        while b != l[0] and b in nx:
            l.append(b)
            b = nx.pop(b)
        L.append(l)
    return sorted(L, key=len, reverse=True)


def resample(P, n, closed=True, sm=0):
    Q = np.vstack([P, P[:1]]) if closed else P
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n, endpoint=not closed)
    R = np.stack([np.interp(t, s, Q[:, k]) for k in range(3)], 1)
    return nd.gaussian_filter1d(R, sm, axis=0, mode='wrap' if closed else 'nearest') if sm else R


# prof rows: (along D, along N, rib strength); closed cross-section
def sweep(P, N, D, prof, ribs=0, amp=0, closed=True):
    n = len(P)
    m = len(prof)
    rb = np.where(np.arange(n) // 2 % 2, 1, -1) * amp if ribs else np.zeros(n)
    V = np.vstack([P + D * a + N * (b + rb[:, None] * c) for (a, b, c) in prof])
    F = []
    for j in range(m):
        k = (j + 1) % m
        for i in range(n if closed else n - 1):
            F.append([j * n + i, j * n + (i + 1) % n, k * n + (i + 1) % n, k * n + i])
    c = V[F[0]].mean(0)
    return (V, F)


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-09)


def tube(P, r, k=10, cap=True):
    P = np.asarray(P, float)
    T = unit(np.gradient(P, axis=0))
    r = np.broadcast_to(r, (len(P),))
    up = np.array([1.0, 0, 0]) if abs(T[0][0]) < 0.8 else np.array([0, 1.0, 0])
    V = []
    for p, t, q in zip(P, T, r):
        up = up - t * (up @ t)
        up /= np.linalg.norm(up)
        w = np.cross(t, up)
        V += [p + q * (up * np.cos(a) + w * np.sin(a)) for a in np.arange(k) * 2 * np.pi / k]
    n = len(P)
    F = [
        [j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i]
        for j in range(n - 1)
        for i in range(k)
    ]
    if cap:
        F += [list(range(k))[::-1], [(n - 1) * k + i for i in range(k)]]
    return (np.array(V), F)


def join(*A):
    V = []
    F = []
    n = 0
    [(V.append(v), F.extend([[i + n for i in q] for q in f]), (n := (n + len(v)))) for (v, f) in A]
    return (np.vstack(V), F)
