"""Procedural stylised canvas sneaker (Blender 5.x).

    ob = make_shoe("ShoeL", "low", colours, .235, .105, .125, .042)

LEFT shoe, metres, Z up, toe to -Y, sole at z=0, origin on the ground under the
ankle centre, outer side of the foot = +X. Mirror it for the right foot.

How it works: the shoe is modelled symmetric in a straight space where the body
is one implicit surface (foot + ankle, smooth union). Every part (cap, facing,
tongue, laces, stitches) is ray-projected on that surface with its own lift, so
parts sit on each other. A last pass (_warp) bends it to a left-foot last.
"""
import math
import bpy
import numpy as np

_RUB, _LACE = (244, 238, 232), (250, 248, 245)


def _c(canvas, stitch, stripe, skin, eyelet=(206, 206, 210)):
    return dict(canvas=canvas, rubber=_RUB, lace=_LACE, stripe=stripe,
                stitch=stitch, eyelet=eyelet, skin=skin)



_KEYS = ("canvas", "rubber", "lace", "stripe", "stitch", "eyelet", "skin")
_AX = .255          # ankle centre, fraction of length from the heel
_CAP = .765         # rear edge of the toe cap


# ---------------------------------------------------------------- small maths
def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def _smooth(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _spline(xs, ys):
    """Monotone-ish cubic Hermite interpolation of a table."""
    xs, ys = np.array(xs, float), np.array(ys, float)
    d = np.diff(ys) / np.diff(xs)
    m = np.concatenate([[d[0]], np.where(d[1:] * d[:-1] > 0, 2 * d[1:] * d[:-1] / (d[1:] + d[:-1] + 1e-12), 0), [d[-1]]])

    def f(x):
        x = np.clip(x, xs[0], xs[-1])
        i = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
        h = xs[i + 1] - xs[i]
        t = (x - xs[i]) / h
        return ((1 + 2 * t) * (1 - t) ** 2 * ys[i] + t * (1 - t) ** 2 * h * m[i]
                + t * t * (3 - 2 * t) * ys[i + 1] + t * t * (t - 1) * h * m[i + 1])
    return f


def _resample(P, n, closed=False, extra=()):
    """n points equally spaced along polyline P; extra arrays follow."""
    P = np.asarray(P, float)
    ext = [np.asarray(e, float) for e in extra]
    if closed:
        P = np.vstack([P, P[:1]])
        ext = [np.concatenate([e, e[:1]]) for e in ext]
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.linspace(0, d[-1], n + 1)[:-1] if closed else np.linspace(0, d[-1], n)
    g = lambda A: np.stack([np.interp(t, d, A[:, k]) for k in range(A.shape[1])], 1)
    out = g(P)
    return (out, *[g(e) for e in ext]) if ext else out


# ---------------------------------------------------------------- mesh builder
class _Mesh:
    def __init__(self):
        self.v, self.f, self.m, self.w = [], [], [], []
        self.n = 0

    def add(self, V, F, mat, N=None, weight=None):
        """N = approximate outward direction per vertex, fixes the winding."""
        V = np.asarray(V, float)
        F = [tuple(f) for f in F]
        if N is not None:
            s = 0.
            for f in F:
                a, b, c = V[f[0]], V[f[1]], V[f[2]]
                s += float(np.dot(np.cross(b - a, c - a), sum(N[i] for i in f)))
            if s < 0:
                F = [f[::-1] for f in F]
        mats = mat if isinstance(mat, list) else [mat] * len(F)
        self.v.append(V)
        self.f += [tuple(i + self.n for i in f) for f in F]
        self.m += mats
        self.w.append(np.zeros(len(V)) if weight is None else np.asarray(weight, float))
        self.n += len(V)

    def rings(self, R, mat, closed=True, caps=(True, True), N=None, weight=None):
        """Stack of rings (k, n, 3). mat is a key, or a list per ring gap."""
        R = np.asarray(R, float)
        k, n = R.shape[:2]
        V = R.reshape(-1, 3)
        F, M = [], []
        mats = mat if isinstance(mat, list) else [mat] * (k - 1)
        for j in range(k - 1):
            for i in range(n if closed else n - 1):
                a, b = j * n + i, j * n + (i + 1) % n
                F.append((a, b, b + n, a + n))
                M.append(mats[j])
        if N is None:
            c = R.mean(1, keepdims=True)
            N = (R - c).reshape(-1, 3)
        W = None if weight is None else np.repeat(weight, n)
        V = list(V)
        N = list(N)
        for end, j in ((0, 0), (1, k - 1)):
            if caps[end] and closed:          # fan to a centre vertex
                V.append(R[j].mean(0))
                N.append(np.zeros(3))
                c = len(V) - 1
                if W is not None:
                    W = np.append(W, weight[j])
                for i in range(n):
                    a, b = j * n + i, j * n + (i + 1) % n
                    F.append((b, a, c) if end == 0 else (a, b, c))
                    M.append(mats[0] if end == 0 else mats[-1])
        self.add(np.array(V), F, M, np.array(N), W)

    def tube(self, P, N, w, t, mat, n=8, closed=False, power=2.0, weight=None, round_ends=True):
        """Cord / flat ribbon along P. w, t = half width (in surface), half thickness."""
        P, N = np.asarray(P, float), _unit(np.asarray(N, float))
        m = len(P)
        w = np.broadcast_to(np.asarray(w, float), (m,)).copy()
        t = np.broadcast_to(np.asarray(t, float), (m,)).copy()
        if closed:
            T = _unit(np.roll(P, -1, 0) - np.roll(P, 1, 0))
        else:
            T = _unit(np.gradient(P, axis=0))
            if round_ends:                    # hemispherical-looking ends
                P = np.vstack([P[0] - T[0] * w[0] * .45, P, P[-1] + T[-1] * w[-1] * .45])
                N = np.vstack([N[:1], N, N[-1:]])
                T = np.vstack([T[:1], T, T[-1:]])
                w = np.concatenate([[w[0] * .5], w, [w[-1] * .5]])
                t = np.concatenate([[t[0] * .5], t, [t[-1] * .5]])
                if weight is not None:
                    weight = np.concatenate([weight[:1], weight, weight[-1:]])
        B = _unit(np.cross(T, N))
        N2 = np.cross(B, T)
        a = np.arange(n) * 2 * math.pi / n + math.pi / n
        ca = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / power)
        sa = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / power)
        O = ca[None, :, None] * w[:, None, None] * B[:, None] + sa[None, :, None] * t[:, None, None] * N2[:, None]
        R = P[:, None] + O
        if closed:
            R = np.concatenate([R, R[:1]])
            O = np.concatenate([O, O[:1]])
            V, F = R[:-1].reshape(-1, 3), []
            for j in range(m):
                for i in range(n):
                    j2, i2 = (j + 1) % m, (i + 1) % n
                    F.append((j * n + i, j * n + i2, j2 * n + i2, j2 * n + i))
            self.add(V, F, mat, O[:-1].reshape(-1, 3))
        else:
            self.rings(R, mat, N=O.reshape(-1, 3), weight=weight)

    def panel(self, P, N, H, mat, sink=.0015, merge=None):
        """Raised patch from grids P, N (a, b, 3), H lift; border folds under."""
        a, b = P.shape[:2]
        V = (P + N * H[..., None]).reshape(-1, 3)
        base = (P - N * sink).reshape(-1, 3)
        Nn = N.reshape(-1, 3)
        F = [(i * b + j, i * b + j + 1, (i + 1) * b + j + 1, (i + 1) * b + j) for i in range(a - 1) for j in range(b - 1)]
        if merge is not None:                 # weld list of (i, j) index pairs
            mp = np.arange(a * b)
            for x, y in merge:
                mp[y] = x
            F = [tuple(dict.fromkeys(int(mp[i]) for i in f)) for f in F]
            F = [f for f in F if len(f) > 2]
        cnt = {}
        for f in F:
            for i in range(len(f)):
                e = (f[i], f[(i + 1) % len(f)])
                cnt[frozenset(e)] = None if frozenset(e) in cnt else e
        new, V, Nn = {}, list(V), list(Nn)

        def low(i):
            if i not in new:
                V.append(base[i])
                Nn.append(Nn[i])
                new[i] = len(V) - 1
            return new[i]
        for e in [e for e in cnt.values() if e]:
            F.append((e[1], e[0], low(e[0]), low(e[1])))
        used = sorted({i for f in F for i in f})
        rm = {o: k for k, o in enumerate(used)}
        self.add(np.array([V[i] for i in used]), [tuple(rm[i] for i in f) for f in F], mat, np.array([Nn[i] for i in used]))

    def stitches(self, P, N, lift, k, closed=False):
        """Row of short raised thread dashes along a surface polyline."""
        P, N = np.asarray(P) + np.asarray(N) * lift, np.asarray(N)
        L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
        n = max(2, int(round(L / (.0056 * k))))
        Q, M = _resample(P, n * 5 + 1, extra=(N,))
        for i in range(n):
            a, b = i * 5 + 1, i * 5 + 4
            p = np.stack([Q[a], (Q[a + 1] + Q[b - 1]) / 2 + _unit(M[a + 1]) * .0002 * k, Q[b]])
            T = _unit(p[2] - p[0])
            U = _unit(M[a + 1])
            B = np.cross(T, U)
            w, h = .00068 * k, .00048 * k
            V, Nn = [p[0] - T * h * .6, p[2] + T * h * .6], [-T, T]
            for c in (p[0] + T * h * .4, p[2] - T * h * .4):
                V += [c - B * w - U * h * .5, c + U * h, c + B * w - U * h * .5]
                Nn += [-B, U, B]
            self.add(V, [(2, 3, 6, 5), (3, 4, 7, 6), (0, 3, 2), (0, 4, 3), (1, 5, 6), (1, 6, 7)], "stitch", Nn)


# ---------------------------------------------------------------- shoe body
class _Body:
    """Implicit upper in straight space: x across, s = metres from heel, z up."""

    def __init__(self, L, W, az, ar, style, seed):
        self.L, self.W, self.k = L, W, L / .235
        k = self.k
        self.hs = .150 * L                                 # sole height
        self.zt = min((.455 if style == "low" else .490) * L, az - .011 * k)   # top of the lacing
        sc = (self.zt / L - .262) / (.455 - .262)
        t = _spline([0, .02, .06, .12, .22, .34, .42, .52, .62, .70, .765],
                    [.27, .37, .45, .49, .495, .48, .445, .383, .325, .285, .262])
        self.H0 = lambda u: .262 + (t(u) - .262) * np.where(t(u) > .262, sc, 1)
        self.w0 = _spline([0, .10, .25, .42, .58, .72, .85, 1], [.43, .432, .43, .437, .475, .50, .49, .47])
        self.inset = .0045 * k
        self.ar = ar + (.0012 * k if style == "low" else .0008 * k)
        self.fold = .0 if style == "low" else 1.
        self.ph = (seed * 2.399) % 6.283
        self.ay = .5 if style == "low" else 1.05
        self.top = az + .008 * k                           # high-top collar height

    def half(self, u, W):
        """Half width of the outline at fraction u of the length."""
        u = np.clip(u, 0, 1)
        h = np.clip((.20 - u) / .20, 0, 1)
        t = np.clip((u - .70) / .30, 0, 1)
        return self.w0(u) * W * (1 - h ** 2.5) ** (1 / 2.3) * (1 - t ** 2.7) ** (1 / 2.25)

    def outline(self, L, W, s0, n):
        """Closed outline, first point at the toe tip, going to +x."""
        a = np.linspace(0, math.pi, 400)
        u = .5 + .5 * np.cos(a)
        u = np.where(np.abs(u - .5) > .4999, np.round(u), u)
        x = self.half(u, W)
        R = np.stack([x, s0 + u * L, 0 * x], 1)
        P = np.vstack([R, (R * [-1, 1, 1])[-2:0:-1]])
        return _resample(P, n, closed=True)

    def f(self, P):
        L, k = self.L, self.k
        i = self.inset
        u = (P[..., 1] - i) / (L - 2 * i)
        w = np.maximum(self.half(u, self.W - 2 * i), 1e-5)
        q = np.clip((u - _CAP) / (1 - _CAP), 0, 1)
        H = np.maximum(self.H0(u) * L * (1 - q ** 3.0) ** (1 / 3.0), 1e-5)
        A = (np.abs(P[..., 0]) / w) ** 2.35 + (np.maximum(P[..., 2], 0) / H) ** 2.5
        A = (np.minimum(A, 1e6) ** (1 / 2.4) - 1) * .035 * k + np.where((u < 0) | (u > 1), .05, 0)
        # ankle / shaft, only above mid foot height
        ar = self.shaft(P[..., 2])
        ry = ar * (1.0 if self.ay < 1 else self.ay)
        B = (np.sqrt((P[..., 0] / ar) ** 2 + ((P[..., 1] - _AX * L) / ry) ** 2) - 1) * ar
        kk = .010 * k
        h = np.clip(.5 + .5 * (B - A) / kk, 0, 1)
        d = B * (1 - h) + A * h - kk * h * (1 - h)
        # soft canvas folds: round the ankle bend (high) and at the ball flex
        z, s, sd = P[..., 2] / L, P[..., 1] / L, _smooth(.25, .8, np.abs(P[..., 0]) / (.4 * self.W))
        sx = np.where(P[..., 0] < 0, 1.3, 0)
        if self.fold:
            d = d - self.folds(P)
        return d + .0007 * k * sd * np.sin(2 * math.pi * (s + .35 * z) / .075 + self.ph + sx) * _smooth(.46, .58, s) * (1 - _smooth(.66, .74, s)) * _smooth(.13, .19, z) * (1 - _smooth(.19, .27, z))

    def folds(self, P):
        """High top: radial offset (+ = out) of three soft slanted creases round
        the ankle. Faded out in front (under the facings) and at the collar."""
        L, k = self.L, self.k
        x, y, z = P[..., 0], P[..., 1] - _AX * L, P[..., 2]
        r = np.maximum(np.sqrt(x * x + y * y), 1e-6)
        front, side = y / r, np.where(x < 0, -1., 1.)
        out = 0.
        span = self.top - .27 * L
        # (height along the shaft, slope front/back, amplitude, phase)
        for h, sl, amp, ph in ((.10, .15, 1.3, 0.), (.40, -.17, 1.55, 2.1), (.70, .10, .9, 4.0)):
            zc = .27 * L + span * (h + sl * front) + .0016 * k * side * math.sin(ph + self.ph)
            t = (z - zc) / (.0074 * k)
            ridge = np.exp(-t * t) - .6 * np.exp(-(t + 1.4) ** 2)       # roll over a tuck
            vary = .78 + .22 * np.sin(2 * np.arctan2(x, y) + ph + self.ph)
            out = out + amp * .001 * k * ridge * vary
        return out * (1 - _smooth(.35, .85, front)) * _smooth(.22 * L, .30 * L, z) * (1 - _smooth(self.top - .016 * k, self.top - .006 * k, z))

    def shaft(self, z):
        """Ankle radius by height: never wider than the heel down in the shoe."""
        fr = _smooth(.13 * self.L, .40 * self.L, z)
        r = self.ar * fr + min(self.ar, .362 * self.W) * (1 - fr)
        if self.fold:                 # full at the ankle, drawn in above, easing open at the collar
            t = np.clip((np.asarray(z, float) - .27 * self.L) / (self.top - .27 * self.L), 0, 1)
            r = r + np.interp(t, [0, .2, .5, .72, 1], [0, .0016, -.0018, -.0030, -.0006]) * self.k * _smooth(0, .12, t)
        return r

    def grad(self, P):
        e = 2e-4
        g = np.stack([self.f(P + np.eye(3)[a] * e) - self.f(P - np.eye(3)[a] * e) for a in range(3)], -1)
        return _unit(g)

    def ray(self, O, D):
        """Surface point and normal along rays from inside points O."""
        D = _unit(np.asarray(D, float))
        O = np.broadcast_to(np.asarray(O, float), D.shape)
        lo, hi = np.zeros(D.shape[:-1]), np.full(D.shape[:-1], .9 * self.L)
        for _ in range(34):
            m = (lo + hi) / 2
            ins = self.f(O + D * m[..., None]) < 0
            lo, hi = np.where(ins, m, lo), np.where(ins, hi, m)
        P = O + D * lo[..., None]
        return P, self.grad(P)

    def build_instep(self, ztop):
        """Table (q, e): q = arc along the centre line from the cap edge, e = arc sideways."""
        L = self.L
        O = np.array([0, .30 * L, .15 * L])
        a = np.radians(np.linspace(8, 80, 700))
        P, N = self.ray(O, np.stack([0 * a, np.cos(a), np.sin(a)], 1))
        ok = P[:, 2] < ztop
        P, N = P[ok], N[ok]
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        d -= np.interp(-_CAP * L, -P[:, 1], d)
        self.q = np.linspace(d[0], d[-1], 90)
        I = lambda A: np.stack([np.interp(self.q, d, A[:, c]) for c in range(3)], 1)
        Pc, Nc = I(P), I(N)
        for _ in range(6):                    # relax normals so section planes never cross
            Nc = _unit(np.vstack([Nc[:1], (Nc[:-2] + 2 * Nc[1:-1] + Nc[2:]) / 4, Nc[-1:]]))
        b = np.linspace(0, math.radians(135), 60)
        dep = .030 * self.k
        C = (Pc - Nc * dep)[:, None]
        X = np.array([1., 0, 0])
        S, SN = self.ray(np.broadcast_to(C, (90, 60, 3)), np.cos(b)[None, :, None] * Nc[:, None] + np.sin(b)[None, :, None] * X)
        arc = np.concatenate([np.zeros((90, 1)), np.cumsum(np.linalg.norm(np.diff(S, axis=1), axis=2), 1)], 1)
        self.e = np.linspace(0, .085 * self.k, 100)
        g = lambda A: np.stack([[np.interp(self.e, arc[i], A[i, :, c]) for c in range(3)] for i in range(90)]).transpose(0, 2, 1)
        self.TP, self.TN = g(S), _unit(g(SN))
        self.zq = Pc[:, 2]

    def at(self, q, e):
        """Point and normal at instep coordinates."""
        q, e = np.broadcast_arrays(np.asarray(q, float), np.asarray(e, float))
        i = np.clip((q - self.q[0]) / (self.q[1] - self.q[0]), 0, 88.999)
        j = np.clip(np.abs(e) / self.e[1], 0, 98.999)
        a, b = i.astype(int), j.astype(int)
        s, t = (i - a)[..., None], (j - b)[..., None]
        g = lambda A: (A[a, b] * (1 - s) + A[a + 1, b] * s) * (1 - t) + (A[a, b + 1] * (1 - s) + A[a + 1, b + 1] * s) * t
        sg = np.where(e < 0, -1., 1.)[..., None] * [1, 0, 0] + [0, 1, 1]
        return g(self.TP) * sg, _unit(g(self.TN) * sg)

    def polar(self, th, z):
        """Point at azimuth th around the ankle axis (0 = heel, + = +x)."""
        th, z = np.broadcast_arrays(np.asarray(th, float), np.asarray(z, float))
        O = np.stack([0 * z, 0 * z + _AX * self.L, z], -1)
        return self.ray(O, np.stack([np.sin(th), -np.cos(th), 0 * z], -1))

    def side(self, s, z, sg):
        """Point seen from the side at length s, height z."""
        s, z = np.broadcast_arrays(np.asarray(s, float), np.asarray(z, float))
        return self.ray(np.stack([0 * s, s, z], -1), np.broadcast_to([float(sg), 0, 0], s.shape + (3,)))


def _warp(P, L, W):
    """Straight symmetric space -> left foot last (big toe side -X), toe spring."""
    P = P.copy()
    x, s, z = P[:, 0].copy(), P[:, 1].copy(), P[:, 2].copy()
    u = s / L
    xn = x / (.5 * W)
    waist = np.exp(-((u - .44) / .13) ** 2)
    low = 1 - _smooth(.25 * L, .45 * L, z)
    x2 = x + W * (.018 * waist * low * np.clip(-xn, 0, 1) ** 2 * 2 + .010 * waist * low * np.clip(xn, 0, 1))
    x2 += W * (-.055 * _smooth(.55, 1.0, u) + .012 * _smooth(.35, .6, u))
    s2 = s - .038 * L * xn * _smooth(.60, 1.0, u)
    z2 = z + .026 * L * np.clip((u - .70) / .30, 0, 1.1) ** 2
    return np.stack([x2, _AX * L - s2, z2], 1)


# ---------------------------------------------------------------- parts
def _sole(M, b, L, W, k):
    hs, tb = b.hs, .0022 * k
    n = 64
    O = b.outline(L - tb, W - 2 * tb, 0, n)
    T = _unit(np.roll(O, -1, 0) - np.roll(O, 1, 0))
    N = np.stack([-T[:, 1], T[:, 0], 0 * T[:, 0]], 1)
    N *= np.sign((N * (O - O.mean(0))).sum())
    mm = .001 * k
    prof = [(-13, 0), (-4.2, 0), (-1.4, .9 * mm / hs), (-.2, .10), (.1, .24), (.1, .40), (-.55, .425), (-.55, .565), (.1, .59),
            (0, .80), (.1, .835), (.75, .86), (.75, .93), (-.1, .965), (-1.6, 1.0), (-9, 1.0), (-15, .97)]
    mats = ["rubber"] * (len(prof) - 1)
    mats[6] = mats[5] = mats[7] = "stripe"
    mats[11] = mats[10] = mats[12] = "stripe"
    R = np.stack([O + N * o * mm + [0, 0, z * hs] for o, z in prof])
    # heel end is slightly rolled
    M.rings(R, mats, N=np.concatenate([np.tile(N, (len(prof) - 1, 1)) * 1.0, N * 0]))

    # thick front bumper, wraps the toe, square ended like the drawings
    A = np.vstack([O, O])
    NN = np.vstack([N, N])
    P = A[n // 2: n // 2 + n]
    PN = NN[n // 2: n // 2 + n]
    keep = P[:, 1] > .565 * L
    P, PN = P[keep], PN[keep]
    P, PN = _resample(P, 44, extra=(PN,))
    PN = _unit(PN)
    T = _unit(np.gradient(P, axis=0))
    prf = [(-.6, .045), (1.2, .055), (2.0, .12), (2.3, .28), (2.35, .50), (2.2, .68), (1.9, .775), (1.1, .825), (-.6, .835)]
    R = []
    for i in range(len(P)):
        R.append([P[i] + PN[i] * o * mm + [0, 0, z * hs] for o, z in prf])
    R = np.array(R)
    e0, e1 = R[0] - T[0] * .8 * mm, R[-1] + T[-1] * .8 * mm   # rounded ends
    e0 = e0 - PN[0] * np.maximum(np.array([o for o, _ in prf]) - .9, 0)[:, None] * mm
    e1 = e1 - PN[-1] * np.maximum(np.array([o for o, _ in prf]) - .9, 0)[:, None] * mm
    c0 = P[0] - PN[0] * .6 * mm - T[0] * .8 * mm + np.array([[0, 0, z * hs] for _, z in prf])
    c1 = P[-1] - PN[-1] * .6 * mm + T[-1] * .8 * mm + np.array([[0, 0, z * hs] for _, z in prf])
    R = np.concatenate([[c0], [e0], R, [e1], [c1]])
    NR = np.repeat(np.vstack([PN[:1], PN[:1], PN, PN[-1:], PN[-1:]]), len(prf), 0)
    M.rings(R, "rubber", closed=False, N=NR)

    # embossed diamond pattern
    zs, os = [z for _, z in prf], [o for o, _ in prf]
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    cnt = 24
    run = d[-1] * .985 / cnt * 1.5
    z0, z1 = .15, .72
    for sg in (1, -1):
        for i in range(cnt):
            c = d[-1] * (i + .5) / cnt
            ts = np.linspace(-.5, .5, 4)
            a = c + ts * run * sg
            if a.min() < .002 * k or a.max() > d[-1] - .002 * k:
                continue
            z = z0 + (z1 - z0) * (ts + .5)
            p = np.stack([np.interp(a, d, P[:, j]) for j in range(3)], 1)
            nn = _unit(np.stack([np.interp(a, d, PN[:, j]) for j in range(3)], 1))
            p = p + nn * (np.interp(z, zs, os) * mm - .05 * mm + (.08 * mm if sg > 0 else 0))[:, None]
            p[:, 2] = z * hs
            B = np.cross(_unit(np.gradient(p, axis=0)), nn)
            R = np.stack([p - B * .8 * mm - nn * .15 * mm, p + nn * .72 * mm, p + B * .8 * mm - nn * .15 * mm], 1)
            M.rings(R, "rubber", closed=False, N=np.stack([nn - B, nn, nn + B], 1).reshape(-1, 3))


def _toe_cap(M, b, k):
    L = b.L
    O = np.array([0, _CAP * L, .085 * L])
    al = np.linspace(-.12, math.pi + .12, 27)
    top = np.clip(np.sin(al), 0, 1)
    rows = np.concatenate([[1, .992, .975], np.linspace(.92, .06, 9)])
    lift = np.array([.9, 2.2, 2.8] + [2.9] * 9) * .001 * k
    mx = math.pi / 2 + .16 * top
    psi = rows[:, None] * mx
    D = np.stack([np.sin(psi) * np.cos(al), np.cos(psi), np.sin(psi) * np.sin(al)], -1)
    P, N = b.ray(O, D)
    M.panel(P, N, np.repeat(lift[:, None], 27, 1), "rubber")
    # stitch row just behind the cap edge is on the vamp
    p2 = mx + .10
    D = np.stack([np.sin(p2) * np.cos(al), np.cos(p2), np.sin(p2) * np.sin(al)], -1)[4:-4]
    return b.ray(O, D)


def _collar_z(b, th, style, az):
    """Collar height by azimuth (0 = heel, pi = front)."""
    L, k = b.L, b.k
    if style == "high":
        return np.full(np.shape(th), az + .008 * k)
    f = -np.cos(th)
    r = b.zt / (.455 * L)
    z = .292 + .034 * np.clip(-f, 0, 1) ** 1.6 + .128 * _smooth(-.85, 1.05, f) ** 1.7
    return np.minimum(z * L * r, az - .012 * k)


def _upper(M, b, style, az, k):
    L = b.L
    n, m = 56, 15 if style == "low" else 22
    base = b.outline(L, b.W, 0, n)
    ab = np.unwrap(np.arctan2(base[:, 0], base[:, 1] - .5 * L))
    at = np.arange(n) * 2 * math.pi / n
    zc = _collar_z(b, math.pi - at, style, az)
    v = np.linspace(0, 1, m) ** .9
    zb = .125 * L
    z = zb + (zc[None] - zb) * v[:, None]
    zr = _smooth(0, 1, np.clip((z - zb) / (.30 * L), 0, 1))
    an = ab + (at - ab) * zr
    O = np.stack([0 * z, L * (.5 + (_AX - .5) * zr), z], -1)
    # tilt the front rays so rows are evenly spaced over the toe box and instep
    qc = float(np.interp(zc[0], b.zq, b.q))
    T = b.at(b.q[0] + (qc - b.q[0]) * v, 0.)[0]
    el = np.arctan2(T[:, 2] - z[:, 0], T[:, 1] - O[:, 0, 1])
    el[[0, -1]] = 0
    el = el[:, None] * np.clip(np.cos(an), 0, 1) ** 2
    P, N = b.ray(O, np.stack([np.sin(an) * np.cos(el), np.cos(an) * np.cos(el), np.sin(el)], -1))
    # duck under cap and vamp, which cover it there
    P = P - N * (.0022 * k * _smooth(.70, .77, P[..., 1] / L) * _smooth(.17 * L, .20 * L, P[..., 2]))[..., None]
    top, tn = P[-1], N[-1]
    ax = np.array([0, _AX * L, 0])
    inw = _unit((ax - top) * [1, 1, 0])
    lining = np.stack([top + inw * .004 * k, top + inw * .005 * k - [0, 0, .010 * k]])
    M.rings(np.concatenate([P, lining]), "canvas", N=np.concatenate([N, inw[None], inw[None]]).reshape(-1, 3))

    # padded collar edge
    c = top + inw * .0012 * k
    if style == "low":                        # ease the roll round the corner of the facing
        for _ in range(3):
            c = (np.roll(c, 1, 0) + 2 * c + np.roll(c, -1, 0)) / 4
            tn = _unit(np.roll(tn, 1, 0) + 2 * tn + np.roll(tn, -1, 0))
    M.tube(c, tn, .0042 * k, .0034 * k, "canvas", n=8, closed=True)
    # closed tube up into the trouser cuff
    a = np.arange(32) * 2 * math.pi / 32
    if style == "high":
        zz = [az - .004 * k, az + .010 * k, az + .0185, az + .020]
        rr = [b.ar - .003 * k] * 3 + [b.ar - .0055 * k]
        ry, mat = b.ay, "canvas"
    else:
        lo = .20 * L
        zz = [lo] + list(np.linspace(.25 * L, az + .0185, 8)) + [az + .020]
        sl = [.93, .985, .985, .975, .965, .965, .975, .99, 1.0, 1.0]     # slim above the shoe
        rr = [(float(b.shaft(z)) - .0012 * k) * f for z, f in zip(zz, sl)]
        rr[-1] -= .0025
        ry, mat = 1.0, "skin"
    R = np.array([[[r * math.sin(t), _AX * L + r * ry * math.cos(t), zq] for t in a] for r, zq in zip(rr, zz)])
    M.rings(R, mat)

    # stitching under the collar, split by the facings and the heel strip
    if style == "low":
        for sg in (1, -1):
            th = np.linspace(.36, 2.05, 40) * sg
            p, nn = b.polar(th, _collar_z(b, th, style, az) - .0078 * k)
            M.stitches(p, nn, .0002 * k, k)
    return zc


def _heel(M, b, style, az, k):
    L = b.L
    ztop = float(_collar_z(b, 0., style, az)) - .001 * k
    nz = 12 if style == "low" else 22
    zs = np.linspace(.13 * L, ztop, nz)
    wd = (.0085 + .0035 * (1 - np.linspace(0, 1, nz))) * k
    cols = np.array([-1, -.88, -.5, 0, .5, .88, 1])
    R = b.ar + .004 * k
    P, N = b.polar(cols[None] * wd[:, None] / R, zs[:, None])
    M.panel(P, N, np.array([.5, 1.3, 1.5, 1.55, 1.5, 1.3, .5])[None].repeat(nz, 0) * .001 * k, "canvas")
    for sg in (1, -1):
        zz = np.linspace(b.hs + .003 * k, ztop - .006 * k, 20)
        w = np.interp(zz, zs, wd) * .68
        p, n = b.polar(sg * w / R, zz)
        M.stitches(p, n, .0015 * k, k)
        # curved heel counter seam
        t = np.linspace(0, 1, 30)
        s = (.33 - .155 * t ** 2.2) * L if style == "high" else (.29 - .12 * t ** 2.2) * L
        hi = .40 * L if style == "high" else .262 * L
        hi = min(hi, az - .016 * k)
        z = b.hs + .002 * k + (hi - b.hs) * np.sin(t * math.pi / 2)
        th0 = .55
        p, n = b.side(s, z, sg)
        if style == "high":
            M.stitches(p, n, .0002 * k, k)


def _front(M, b, style, az, k, cap_line):
    """Vamp + eyelet facings, tongue, eyelets, laces, bow."""
    L = b.L
    mm = .001 * k
    zc = float(_collar_z(b, math.pi, style, az))
    qc = float(np.interp(zc, b.zq, b.q))                   # collar at the front
    q_top = float(np.interp(b.zt - .004 * k, b.zq, b.q))   # last eyelet row
    q_th = .0125 * k                                       # throat of the opening
    q_end = qc - (.001 if style == "low" else .003) * k
    E = lambda q: (np.sqrt(np.clip((q - q_th) / (.010 * k), 0, 1)) * 9.5 + 4.0 * _smooth(q_th, q_top, q)) * mm
    q = np.concatenate([[-.006 * k], np.linspace(.0015 * k, q_th, 4), q_th + np.array([.0006, .002, .0045, .008]) * k,
                        np.linspace(q_th + .014 * k, q_end, 12)])
    e0 = E(q)
    wd = np.array([0, .7, 2.2, 8, 14.5, 17.3, 18.]) * mm
    flare = lambda x: 46 * (1 - _smooth(-.012 * k, .024 * k, x)) ** 1.6 * mm
    ew = wd[None] + (wd[None] / wd[-1]) ** 1.0 * flare(q)[:, None]
    hh = np.array([1.5, 2.3, 2.5, 2.5, 2.3, 1.6, .6]) * mm
    H = np.repeat(hh[None], len(q), 0)
    H[e0 < 1e-6, 0] = hh[2]
    H[e0 < 1e-6, 1] = hh[2]
    H *= (.25 + .75 * _smooth(.004 * k, .0115 * k, q))[:, None]
    if style == "low":
        H[-1] *= .5

    def reach(e):
        """How much further a line at lateral distance e runs until it meets the collar."""
        x = q_end + np.linspace(0, .045 * k, 90)
        p = b.at(x, e)[0]
        z = _collar_z(b, np.arctan2(p[:, 0], _AX * L - p[:, 1]), style, az) - .0008 * k
        over = np.nonzero(p[:, 2] > z)[0]
        return x[over[0] if len(over) else -1] - q_end if style == "low" else 0.
    ext = np.array([reach(e) for e in e0[-1] + wd])
    qg = q[:, None] + ext[None] * np.clip((q - q_th) / (q_end - q_th), 0, 1)[:, None] ** 3
    P, N = b.at(qg, e0[:, None] + ew)
    P2, N2 = b.at(qg, -(e0[:, None] + ew))
    nc = len(wd)
    PP, NN, HH = np.concatenate([P2[:, ::-1], P], 1), np.concatenate([N2[:, ::-1], N], 1), np.concatenate([H[:, ::-1], H], 1)
    # one grid across both sides; weld it where closed, open it above the throat
    a, bb = PP.shape[:2]
    left, right = slice(0, nc), slice(nc, 2 * nc)
    cl = int((e0 < 1e-6).sum())
    G = np.concatenate([PP[:, left], PP[:, right]], 0)
    GN = np.concatenate([NN[:, left], NN[:, right]], 0)
    GH = np.concatenate([HH[:, left], HH[:, right]], 0)
    _facing(M, G, GN, GH, a, nc, cl)

    # tongue: soft, a little longer than the collar
    q_t1 = qc + .016 * k if style == "low" else qc - .0035 * k
    tq = np.concatenate([[q_th - .004 * k, q_th], np.linspace(q_th + .008 * k, q_t1 - .004 * k, 12), [q_t1 - .0012 * k, q_t1]])
    ec = np.array([-1, -.94, -.8, -.5, 0, .5, .8, .94, 1])
    tw = (E(tq) + 4.5 * mm)
    tw[-2:] *= [.93, .80]
    P, N = b.at(tq[:, None], tw[:, None] * ec)
    puff = 2.6 if style == "low" else .8
    th = np.array([.1, .7, 1.0, 1.25, 1.35, 1.25, 1.0, .7, .1])
    free = _smooth(q_top - .004 * k, q_t1 - .002 * k, tq)[:, None]
    H = (th[None] + free * puff * np.array([.35, .8, 1, 1, 1, 1, 1, .8, .35])) * mm
    H[-1] *= .55
    M.panel(P, N, H, "canvas")
    if style == "low":
        ee = np.linspace(-.72, .72, 16)
        i = float(np.interp(q_t1 - .0042 * k, tq, tw))
        p, nn = b.at(np.full(16, q_t1 - .0042 * k), ee * i)
        M.stitches(p, nn, (1.1 + .92 * puff) * mm, k)

    # facing stitch rows: inner edge + outer edge that drops to the sole
    for sg in (1, -1):
        qq = np.linspace(q_th + .012 * k, q_end - .005 * k, 40)
        p, n = b.at(qq, sg * (E(qq) + 2.1 * mm))
        M.stitches(p, n, 2.55 * mm, k)
        qq = np.linspace(.007 * k, q_end - .005 * k, 60)
        qs = qq + ext[4] * np.clip((qq - q_th) / (q_end - q_th), 0, 1) ** 3
        p, n = b.at(qs, sg * (E(qq) + (15.2 * mm + .9 * flare(qq))))
        ok = p[:, 2] > b.hs + .002 * k
        M.stitches(p[ok], n[ok], 2.1 * mm, k)

    # eyelets and laces
    rows = np.linspace(q_th + .0105 * k, q_top, 4)
    off = 7.4 * mm

    def torus(p, n, r, t, mat):
        x = _unit(np.cross(n, [0.13, 1, .2]))
        y = np.cross(n, x)
        nr = 12
        a = np.arange(nr) * 2 * math.pi / nr
        ring = p + r * (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y)
        M.tube(ring, np.repeat(n[None], nr, 0), t, t * .75, mat, n=6, closed=True)
        d = p + (r - t * .4) * (np.cos(a)[:, None] * x + np.sin(a)[:, None] * y)
        M.add(np.vstack([d, p[None]]), [(i, (i + 1) % nr, nr) for i in range(nr)], "stripe", np.repeat(n[None], nr + 1, 0))

    for r in rows:
        for sg in (1, -1):
            p, n = b.at(r, sg * (E(r) + off))
            torus(p + n * 2.75 * mm, n, 2.9 * mm, 1.05 * mm, "eyelet")
    for s in (.445, .515):                                 # vents on the inner side
        p, n = b.side(s * L, b.hs + .0125 * k, -1)
        torus(p + n * .25 * mm, n, 2.5 * mm, .95 * mm, "eyelet")

    LW, LT = 3.7 * mm, 1.25 * mm

    def lace(qa, qb, lift, bow_q, m=11):
        t = np.linspace(-1, 1, m)
        ea, eb = -(E(qa) + off), E(qb) + off
        e = np.where(t < 0, -ea * t, eb * t)
        qq = (qa + qb) / 2 + (qb - qa) / 2 * t + bow_q * (1 - t * t)
        p, n = b.at(qq, e)
        end = _smooth(.80, 1.0, np.abs(t))
        h = lift(t) * (1 - end) + 2.3 * mm * end
        w = LW * (1 - .30 * end)
        M.tube(p + n * h[:, None], n, w, LT, "lace", n=8, power=2.6)

    for i in range(3):
        d = 1 if i % 2 else -1
        for j, sg in enumerate((d, -d)):
            qa, qb = (rows[i], rows[i + 1]) if sg > 0 else (rows[i + 1], rows[i])
            lace(qa, qb, lambda t, j=j: (2.9 + j * 2.0 * np.exp(-(t / .33) ** 2) + .8 * _smooth(.3, .6, np.abs(t))) * mm, 0)
    for i, r in enumerate(rows):
        s = (.7 if i % 2 else -.7) * mm
        lace(r - s, r + s, lambda t: (5.0 + .5 * (1 - t * t)) * mm, -1.4 * mm)

    # bow on the top row
    qb = rows[-1] - 1.0 * mm
    for sg in (1, -1):
        t = np.linspace(0, 1, 30)
        x = np.sin(math.pi * t) ** .92 * 25.5 * mm
        y = np.sin(2 * math.pi * t) * np.sin(math.pi * t) ** .6 * -8.6 * mm
        an = math.radians(17 if sg > 0 else 23)
        ex, qy = x * math.cos(an) + y * math.sin(an), -x * math.sin(an) + y * math.cos(an)
        p, n = b.at(qb + qy, sg * (ex + .5 * mm))
        h = 8.3 * mm - 1.9 * mm * (x / x.max()) + 1.2 * mm * np.sin(math.pi * t) * (t > .5) * np.sin(2 * math.pi * (t - .5))
        M.tube(p + n * h[:, None], n, 2.5 * mm, 1.55 * mm, "lace", n=10, power=2.3,
               weight=_smooth(.10, .55, x / x.max()), round_ends=False)
        t = np.linspace(0, 1, 13)
        ln = 1.0 if sg > 0 else .9
        ex = (1.5 + 15 * t ** .8 - 3 * t ** 3) * mm * ln
        qy = -(2 + 29 * t ** 1.15) * mm * ln
        p, n = b.at(qb + qy, sg * ex)
        M.tube(p + n * (8.0 * mm - .5 * mm * t)[:, None], n, 2.3 * mm, 1.4 * mm, "lace", n=10, power=2.3,
               weight=_smooth(.05, .45, t))
    p, n = b.at(qb, 0.)
    c = p + n * 8.6 * mm
    y = _unit(np.cross(n, [1., 0, 0]))
    R = []
    for f in np.linspace(-1, 1, 7)[1:-1]:                   # plump knot
        r = math.sqrt(1 - f * f)
        a = np.arange(14) * math.pi / 7
        R.append([c + n * 2.9 * mm * r * math.sin(q_) + y * 4.4 * mm * r * math.cos(q_) * (1) + np.array([1., 0, 0]) * f * 4.6 * mm for q_ in a])
    M.rings(np.array(R), "lace")


def _facing(M, G, GN, GH, a, nc, cl):
    """Left and right facing grids in one array (2a, nc), welded for the first cl rows."""
    V = G + GN * GH[..., None]
    base = G - GN * .0015
    idx = np.arange(2 * a * nc).reshape(2 * a, nc)
    for i in range(cl):
        idx[a + i, 0] = idx[i, nc - 1]
    F = []
    for o in (0, a):
        for i in range(a - 1):
            for j in range(nc - 1):
                F.append((idx[o + i, j], idx[o + i, j + 1], idx[o + i + 1, j + 1], idx[o + i + 1, j]))
    V, base, Nn = list(V.reshape(-1, 3)), base.reshape(-1, 3), list(GN.reshape(-1, 3))
    cnt = {}
    for f in F:
        for i in range(4):
            e = (f[i], f[(i + 1) % 4])
            ke = frozenset(e)
            cnt[ke] = None if ke in cnt else e
    new = {}

    def low(i):
        if i not in new:
            V.append(base[i])
            Nn.append(Nn[i])
            new[i] = len(V) - 1
        return new[i]
    for e in [e for e in cnt.values() if e]:
        F.append((e[1], e[0], low(e[0]), low(e[1])))
    used = sorted({int(i) for f in F for i in f})
    rm = {o: j for j, o in enumerate(used)}
    M.add(np.array([V[i] for i in used]), [tuple(rm[int(i)] for i in f) for f in F], "canvas", np.array([Nn[i] for i in used]))


# ---------------------------------------------------------------- canvas weave
_PITCH = .0012                     # thread spacing, metres
_THREADS, _PX = 32, 16             # per tile; 512 px image
_TILE = _THREADS * _PITCH


def _tile_noise(rng, cells):
    """Seamless smooth noise, about `cells` blobs across the tile, range -1..1."""
    n = _THREADS * _PX
    f = np.fft.fftfreq(n, 1 / n)
    g = np.exp(-(f[None] ** 2 + f[:, None] ** 2) / cells ** 2)
    a = np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * g).real
    return np.clip(a / (2.2 * a.std()), -1, 1)


def _weave():
    """(shade -1..1, tangent normals) of a plain weave; rows are v."""
    rng = np.random.default_rng(7)
    n = _THREADS * _PX
    y, x = np.mgrid[0:n, 0:n]
    i, j = x // _PX, y // _PX
    fx, fy = (x % _PX + .5) / _PX, (y % _PX + .5) / _PX
    over = (i + j) % 2 == 0
    across, along = np.where(over, fx, fy), np.where(over, fy, fx)
    h = np.sin(math.pi * across) ** .7 * (.65 + .35 * np.sin(math.pi * along))
    tone = np.where(over, rng.uniform(-1, 1, _THREADS)[i], rng.uniform(-1, 1, _THREADS)[j])
    h = h * (1 + .22 * tone) + .12 * _tile_noise(rng, 90)
    shade = .50 * (h - h.mean()) / np.abs(h - h.mean()).max() + .22 * tone + .34 * _tile_noise(rng, 7) + .16 * _tile_noise(rng, 26)
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / 2 * _PX * .34
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / 2 * _PX * .34
    nm = _unit(np.stack([-gx, -gy, np.ones_like(h)], -1))
    return np.clip(shade, -1, 1), nm


def _image(name, rgb, data=False):
    img = bpy.data.images.get(name)
    if img:
        return img
    n = rgb.shape[0]
    img = bpy.data.images.new(name, n, n, alpha=False)
    if data:
        img.colorspace_settings.name = "Non-Color"
    px = np.ones((n, n, 4), np.float32)
    px[..., :3] = rgb
    img.pixels.foreach_set(px.ravel())
    img.file_format = "PNG"
    img.pack()
    return img


def _textile(m, p, rgb):
    """Plug the woven base colour and normal map into material m."""
    if p.inputs["Base Color"].is_linked:
        return
    nt = m.node_tree
    shade = nrm = None
    col_name = "shoe_canvas_%02x%02x%02x" % tuple(rgb)
    if not (bpy.data.images.get(col_name) and bpy.data.images.get("shoe_canvas_normal")):
        shade, nrm = _weave()
    col = _image(col_name, None if shade is None else np.clip(np.array(rgb) / 255 * (1 + .06 * shade[..., None]), 0, 1))
    nor = _image("shoe_canvas_normal", None if nrm is None else nrm * .5 + .5, data=True)
    tc = nt.nodes.new("ShaderNodeTexImage")
    tc.image, tc.location = col, (-600, 300)
    nt.links.new(tc.outputs["Color"], p.inputs["Base Color"])
    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image, tn.location = nor, (-600, -100)
    mp = nt.nodes.new("ShaderNodeNormalMap")
    mp.uv_map, mp.location = "UVMap", (-300, -100)
    mp.inputs["Strength"].default_value = .4
    nt.links.new(tn.outputs["Color"], mp.inputs["Color"])
    nt.links.new(mp.outputs["Normal"], p.inputs["Normal"])


def _uvs(me, idx):
    """Box projection at real-world scale for the faces of material slot idx."""
    uv = me.uv_layers.new(name="UVMap")
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    out = np.zeros((len(me.loops), 2), np.float32)
    for f in me.polygons:
        if f.material_index != idx:
            continue
        nn = np.array(f.normal)
        a = int(np.argmax(np.abs(nn)))
        sg = 1. if nn[a] >= 0 else -1.
        for li, vi in zip(f.loop_indices, f.vertices):
            x, y, z = co[vi]
            out[li] = ((sg * y, z), (-sg * x, z), (sg * x, y))[a]
    uv.data.foreach_set("uv", (out / _TILE).ravel())


# ---------------------------------------------------------------- public
_ROUGH = dict(canvas=.92, rubber=.56, lace=.82, stripe=.5, stitch=.8, eyelet=.38, skin=.7)


def _material(name, key, rgb):
    nm = f"{name}_{key}"
    m = bpy.data.materials.get(nm) or bpy.data.materials.new(nm)
    m.use_nodes = True
    p = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    lin = [((c / 255) / 12.92 if c / 255 <= .04045 else ((c / 255 + .055) / 1.055) ** 2.4) for c in rgb]
    p.inputs["Base Color"].default_value = (*lin, 1)
    p.inputs["Roughness"].default_value = _ROUGH[key]
    p.inputs["Specular IOR Level"].default_value = .25
    m.diffuse_color = (*lin, 1)
    if key == "canvas":
        _textile(m, p, rgb)
    return m


def make_shoe(name, style, colors, length, width, ankle_z, ankle_r, seed=0):
    """Build the LEFT shoe and link it to the active collection."""
    if style not in ("low", "high"):
        raise ValueError("style must be 'low' or 'high'")
    L, W = float(length), float(width)
    b = _Body(L, W, ankle_z, ankle_r, style, seed)
    k = b.k
    b.build_instep(ankle_z + .03 * k)
    M = _Mesh()
    _sole(M, b, L, W, k)
    _upper(M, b, style, ankle_z, k)
    cap_line = _toe_cap(M, b, k)
    _heel(M, b, style, ankle_z, k)
    _front(M, b, style, ankle_z, k, cap_line)

    V = np.vstack(M.v)
    u = V[:, 1] / L
    toe = _smooth(.62, .82, u)
    lac = np.concatenate(M.w)
    V = _warp(V, L, W)
    low = V[:, 2] < b.hs                      # exact outer size, ankle stays put
    y0, y1 = V[low, 1].min(), V[low, 1].max()
    V[:, 1] = np.where(V[:, 1] < 0, V[:, 1] * ((1 - _AX) * L / -y0), V[:, 1] * (_AX * L / y1))
    x0, x1 = V[low, 0].min(), V[low, 0].max()
    f = 1 - _smooth(.2 * L, .42 * L, V[:, 2])
    V[:, 0] *= 1 + (W / (x1 - x0) - 1) * f

    keys = [q for q in _KEYS if q in set(M.m)]
    me = bpy.data.meshes.new(f"{name}_shoe")
    me.from_pydata(V.tolist(), [], [tuple(int(i) for i in q[::-1]) for q in M.f])   # _warp mirrors y, so flip
    for q in keys:
        me.materials.append(_material(name, q, colors[q]))
    ix = {q: i for i, q in enumerate(keys)}
    me.polygons.foreach_set("material_index", [ix[q] for q in M.m])
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    _uvs(me, ix["canvas"])
    ob = bpy.data.objects.new(f"{name}_shoe", me)
    bpy.context.collection.objects.link(ob)
    for nm, w in (("toe", toe), ("laces", lac)):
        g = ob.vertex_groups.new(name=nm)
        for i in np.nonzero(w > 1e-4)[0]:
            g.add([int(i)], float(w[i]), "REPLACE")
    return ob
