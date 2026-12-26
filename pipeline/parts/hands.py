"""Procedural stylised hand (LEFT; mirror X for the right).

make_hand(name, skin, nail, length, wrist_r) -> (object, joints)
curl(joints)                                 -> {"index1": Vector, ...}

Space: metres, wrist centre at the origin, fingers along -Z, thumb side -Y,
palm facing -X, back of the hand +X. The body is a signed distance field,
meshed as even quads that are relaxed on the exact surface. Nails are small
closed shells seated in the skin, part of the same object.
"""
import math

import bpy
import numpy as np
from mathutils import Vector

FINGERS = ("index", "middle", "ring", "little")
ALL = FINGERS + ("thumb",)

# Everything below is in units of the hand length.
# knuckle position, fan angle, length from knuckle, relaxed bend per joint, radii at the 4 joints
_F = {   # teenager: longer, slimmer fingers on a narrower palm
    "index":  ((0.010, -0.158, -0.470), -8.0, 0.475, (5, 12, 8),   (0.052, 0.048, 0.044, 0.038)),
    "middle": ((0.018, -0.050, -0.492), -2.0,  0.530, (6, 13, 9),   (0.053, 0.049, 0.045, 0.039)),
    "ring":   ((0.012, 0.056, -0.478),  4.5,   0.490, (8, 15, 10),  (0.051, 0.047, 0.043, 0.037)),
    "little": ((0.000, 0.155, -0.440),  12.0,  0.385, (11, 17, 11), (0.046, 0.042, 0.038, 0.033)),
}
_PHALANX = (0.43, 0.31, 0.26)
_WEB = 0.085
_THUMB = ((-0.045, -0.075, -0.140), (-0.078, -0.215, -0.315),
          (-0.094, -0.315, -0.460), (-0.106, -0.385, -0.610))
_THUMB_R = (0.080, 0.062, 0.055, 0.046)
_THUMB_PALM = (-0.50, 0.84, -0.20)     # direction the thumb's pad faces


def _unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _joints():
    """Joint positions in hand-length units; the middle fingertip lands on z = -1."""
    out = {}
    s = 1.0
    for f in ("middle", "index", "ring", "little"):
        k, fan, ln, bends, _ = _F[f]
        fan = math.radians(fan)
        flat = np.array([0.0, math.sin(fan), -math.cos(fan)])
        palm = np.array([-1.0, 0.0, 0.0])
        offs, a, p = [np.zeros(3)], 0.0, np.zeros(3)
        for b, part in zip(bends, _PHALANX):
            a += math.radians(b)
            p = p + (flat * math.cos(a) + palm * math.sin(a)) * ln * part
            offs.append(p)
        if f == "middle":
            s = (1.0 + k[2]) / -offs[3][2]
        out[f] = np.array([np.array(k) + o * s for o in offs])
    out["thumb"] = np.array(_THUMB)
    return out


def _palm_dir(f):
    return _unit(_THUMB_PALM) if f == "thumb" else np.array([-1.0, 0.0, 0.0])


def _finger_curve(f, J):
    """Dense centre line + radii: soft bends, faint knuckles, plump pad, round tip."""
    R = _THUMB_R if f == "thumb" else _F[f][4]
    d_end = _unit(J[3] - J[2])
    P = np.array([J[0], J[1], J[2], J[3] - d_end * R[3]])
    ext = np.vstack([2 * P[0] - P[1], P, 2 * P[3] - P[2]])
    pts, rad = [], []
    n = 8
    for i in range(3):
        p0, p1, p2, p3 = ext[i:i + 4]
        for t in np.linspace(0, 1, n, endpoint=(i == 2)):
            c = 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                       + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)
            r = R[i] * (1 - t) + R[i + 1] * t
            r *= 1 - 0.045 * math.sin(math.pi * t) * (1 if i < 2 else -0.9)
            if i == 2:                                    # finger pad
                c = c + _palm_dir(f) * 0.07 * R[3] * math.sin(math.pi * t)
            pts.append(c)
            rad.append(r)
    return np.array(pts), np.array(rad)


def _sweep(p, C, r):
    """Distance to a chain of round cones (a cheap lower bound where it is far away)."""
    lo, hi = (C - r[:, None]).min(0), (C + r[:, None]).max(0)
    q = np.maximum(np.maximum(lo - p, p - hi), 0)
    out = np.sqrt(np.einsum("ij,ij->i", q, q))
    near = np.nonzero(out < 0.12)[0]
    if len(near):
        p = p[near]
        best = np.full(len(p), 1e9)
        for a, b, ra, rb in zip(C[:-1], C[1:], r[:-1], r[1:]):
            ab = b - a
            q = p - a
            t = np.minimum(np.maximum(q @ (ab / (ab @ ab)), 0), 1)
            q -= t[:, None] * ab
            best = np.minimum(best, np.sqrt(np.einsum("ij,ij->i", q, q)) - (ra + (rb - ra) * t))
        out[near] = best
    return out


def _ellipsoid(p, c, r, axis=None):
    q = p - np.asarray(c)
    if axis is not None:                                  # long axis = local z
        z = _unit(axis)
        x = _unit(np.array([1.0, 0, 0]) - z * z[0])
        q = q @ np.stack([x, np.cross(z, x), z], 1)
    r = np.asarray(r)
    k0 = np.linalg.norm(q / r, axis=1)
    return k0 * (k0 - 1) / np.maximum(np.linalg.norm(q / r ** 2, axis=1), 1e-9)


def _smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h ** 3 * k / 6


def _ss(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class _Hand:
    def __init__(self, wr, top):
        self.wr, self.top = wr, top
        self.J = _joints()
        self.curves = {f: _finger_curve(f, self.J[f]) for f in ALL}

    def palm(self, p):
        x, y, z = p.T
        wr = self.wr
        # forearm tube -> flattened palm loft
        u = _ss(-0.02, 0.46, -z) * _ss(0.0, 0.08, -z)
        end = np.sqrt(np.clip(1 - (np.clip(-z - 0.30, 0, None) / 0.24) ** 2, 0.02, 1))
        dip = 1 - 0.05 * _ss(0.0, 0.13, -z) * (1 - _ss(0.10, 0.26, -z))
        a = (wr + (0.232 - wr) * u) * end * dip
        b = (wr + (0.100 - wr) * u) * end
        cx, cy = 0.004 * u, 0.002 * u
        qx, qy = x - cx, y - cy
        k0 = np.sqrt((qx / b) ** 2 + (qy / a) ** 2)
        k1 = np.sqrt((qx / b ** 2) ** 2 + (qy / a ** 2) ** 2)
        tube = np.where(k0 < 1e-6, -np.minimum(a, b), k0 * (k0 - 1) / np.maximum(k1, 1e-9))
        lid = np.maximum(z - self.top, -z - 0.52)
        d = -_smin(-tube, -lid, 0.05)
        # knuckle row
        for f in FINGERS:
            k = self.J[f][0]
            r = _F[f][4][0]
            start = np.array([0.004, k[1] * 0.62, -0.24])
            stop = k + np.array([-0.006, 0, 0.0])
            m = _sweep(p, np.array([start, stop]), np.array([0.088, r * 1.08]))
            d = _smin(d, m, 0.075)
        # heel pad on the little-finger side, soft pad under the knuckles
        d = _smin(d, _ellipsoid(p, (-0.052, 0.120, -0.270), (0.062, 0.078, 0.150)), 0.07)
        d = _smin(d, _ellipsoid(p, (-0.036, 0.000, -0.465), (0.048, 0.180, 0.085)), 0.08)
        # webs: thin rounded saddles that end where the gap is wide enough to stay open
        for f, g in zip(FINGERS[:-1], FINGERS[1:]):
            A, B = self.J[f], self.J[g]
            root = (A[0] + B[0]) / 2
            out = root + (_unit(A[1] - A[0]) + _unit(B[1] - B[0])) / 2 * _WEB
            d = _smin(d, _sweep(p, np.array([root, out]), np.array([0.050, 0.036])), 0.06)
        # fleshy web between thumb and index
        d = _smin(d, _sweep(p, np.array([(-0.020, -0.130, -0.330), (-0.034, -0.222, -0.418)]),
                            np.array([0.066, 0.044])), 0.07)
        # thumb base volume
        t = self.J["thumb"]
        d = _smin(d, _ellipsoid(p, t[0] * 0.45 + t[1] * 0.55 + np.array([-0.012, 0.022, 0.0]),
                                (0.082, 0.088, 0.165), t[1] - t[0]), 0.08)
        return d

    def fingers(self, p):
        return {f: _sweep(p, *self.curves[f]) for f in ALL}

    def __call__(self, p):
        palm, fs = self.palm(p), self.fingers(p)
        d = fs["index"]
        for f in FINGERS[1:]:
            d = _smin(d, fs[f], 0.010)                    # tiny round web, no bridging
        return _smin(_smin(palm, d, 0.060), fs["thumb"], 0.080)

    def grad(self, p, e=2e-3):
        g = np.stack([self(p + np.eye(3)[i] * e) - self(p - np.eye(3)[i] * e) for i in range(3)], 1)
        return g / (2 * e)

    def project(self, p, steps=2):
        for _ in range(steps):
            g = self.grad(p)
            p = p - np.clip(self(p), -.02, .02)[:, None] * g / np.maximum((g * g).sum(1), 0.25)[:, None]
        return p


def _surface(h, step):
    """Even quad mesh of the field, relaxed along the surface."""
    import openvdb
    d = np.array([1.18, 0.72, 1.12]) * step               # finer across the finger gaps
    lo = np.array([-0.42, -0.56, -1.06])
    hi = np.array([0.30, 0.36, h.top + 0.04])
    ax = [np.arange(lo[i], hi[i] + d[i], d[i]) for i in range(2)]
    z = [lo[2]]
    while z[-1] < hi[2]:                                  # longer quads up the wrist
        z.append(z[-1] + d[2] * (1 + 0.8 * float(_ss(-0.45, -0.05, z[-1]))))
    ax.append(np.array(z))
    n = [len(a) for a in ax]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    grid = openvdb.FloatGrid(1.0)
    grid.copyFromArray(h(G).reshape(n).astype(np.float32))
    v, tris, quads = grid.convertToPolygons(isovalue=0.0, adaptivity=0.0)
    v = np.stack([np.interp(v[:, i], np.arange(n[i]), ax[i]) for i in range(3)], 1)
    faces = [list(map(int, q)) for q in quads] + [list(map(int, t)) for t in tris]
    e = np.array(sorted({(min(a, b), max(a, b)) for q in faces for a, b in zip(q, q[1:] + q[:1])}))
    for _ in range(14):
        m = _average(v, e)
        v = h.project(v + 0.55 * (m - v), 1)
    v = h.project(v, 2)
    vol = sum(np.dot(v[q[0]], np.cross(v[q[i]], v[q[i + 1]])) for q in faces for i in range(1, len(q) - 1))
    if vol < 0:
        faces = [q[::-1] for q in faces]
    return v, faces, e


def _average(x, e):
    s = np.zeros_like(x)
    c = np.zeros(len(x))
    for a, b in ((0, 1), (1, 0)):
        np.add.at(s, e[:, a], x[e[:, b]])
        np.add.at(c, e[:, a], 1)
    return s / np.maximum(c, 1).reshape((-1,) + (1,) * (x.ndim - 1))


def _weights(h, v, e):
    """{group: weights}; at most one finger touches any vertex, the hand takes the rest."""
    D = h.fingers(v)
    dist = np.stack([D[f] for f in ALL], 1)
    near = dist.argmin(1)
    W = np.zeros((len(v), 5, 3))
    for i, f in enumerate(ALL):
        J = h.J[f]
        R = _THUMB_R if f == "thumb" else _F[f][4]
        d = [_unit(J[k + 1] - J[k]) for k in range(3)]
        nrm = [d[0], _unit(d[0] + d[1]), _unit(d[1] + d[2])]
        ramps = []
        for k in range(3):
            s = (v - J[k]) @ nrm[k]
            w = R[k] * (0.95 if k == 0 else 0.72)
            ramps.append(_ss(-w, w, s) if not (f == "thumb" and k == 0) else _ss(-0.05, 0.16, s))
        own = (near == i) * (1 - _ss(0.03, 0.12 if f == "thumb" else 0.085, D[f]))
        a = own * ramps[0]
        b = a * ramps[1]
        c = b * ramps[2]
        W[:, i] = np.stack([a - b, b - c, c], 1)
    for _ in range(5):
        W = 0.4 * W + 0.6 * _average(W, e)
    for _ in range(12):                                   # the thumb root needs a wider blend
        W[:, 4] = 0.4 * W[:, 4] + 0.6 * _average(W[:, 4], e)
    # a web follows its nearer finger only; between thumb and index the hand takes over
    four = W[:, :4].sum((1, 2))
    th = W[:, 4].sum(1)
    tot = W[:, :4].sum(2)
    win = tot.argmax(1)
    for i in range(4):
        k = np.where(win == i, np.clip(four - th, 0, None) / np.maximum(tot[:, i], 1e-9), 0)
        W[:, i] *= k[:, None]
    W[:, 4] *= (np.clip(th - four, 0, None) / np.maximum(th, 1e-9))[:, None]
    W[W < 0.004] = 0
    out = {f"{f}{k + 1}": W[:, i, k] for i, f in enumerate(ALL) for k in range(3)}
    out["hand"] = 1.0 - sum(out.values())
    return out


def _nail(h, f, rings=6, seg=20):
    """Closed, slightly domed nail seated in the back of the fingertip."""
    J = h.J[f]
    r = (_THUMB_R if f == "thumb" else _F[f][4])[3]
    t = _unit(J[3] - J[2])
    back = -_palm_dir(f)
    back = _unit(back - t * (back @ t))
    side = np.cross(t, back)
    mid = J[3] - t * r * 1.32
    hw, hl = 0.80, 0.88 * r                               # half width (radians), half length

    def surf(rho, ang):
        c, s = np.cos(ang), np.sin(ang)
        n = 2.7                                           # rounded-square outline
        k = (np.abs(c) ** n + np.abs(s) ** n) ** (-1 / n)
        th, along = rho * k * c * hw, rho * k * s * hl
        dirs = back * np.cos(th)[:, None] + side * np.sin(th)[:, None]
        base = mid + t * along[:, None]
        q = base + dirs * r
        for _ in range(6):
            q = q - dirs * h(q)[:, None]
        return q

    ang = np.arange(seg) * 2 * math.pi / seg
    rows = [(0.30, 1), (0.58, 1), (0.80, .92), (0.93, .62), (1.0, 0.0), (1.0, -1.0)][:rings]
    V = [surf(np.zeros(1), np.zeros(1))]
    V[0] = V[0] + h.grad(V[0]) * 0.0042
    for rho, lift in rows:
        q = surf(np.full(seg, rho), ang)
        V.append(q + _unit(h.grad(q)) * 0.0042 * lift)
    V.append(V[-1].mean(0, keepdims=True))
    v = np.vstack(V)
    F = []
    last = len(v) - 1
    for i in range(seg):
        j = (i + 1) % seg
        F.append([0, 1 + i, 1 + j])
        for k in range(len(rows) - 1):
            a, b = 1 + k * seg, 1 + (k + 1) * seg
            F.append([a + i, b + i, b + j, a + j])
        F.append([last, 1 + (len(rows) - 1) * seg + j, 1 + (len(rows) - 1) * seg + i])
    n = np.cross(v[F[0][1]] - v[0], v[F[0][2]] - v[0])
    if n @ back < 0:
        F = [q[::-1] for q in F]
    return v, F


def _material(name, rgb):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    if not m.node_tree:
        m.use_nodes = True
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (x / 255 for x in rgb)]
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*lin, 1)
    b.inputs["Roughness"].default_value = 0.75
    b.inputs["Specular IOR Level"].default_value = 0.25
    m.diffuse_color = (*lin, 1)
    return m


def make_hand(name, skin, nail, length=0.122, wrist_r=0.026):
    """Build the left hand, linked to the active collection. See the module docstring."""
    L = float(length)
    h = _Hand(wrist_r / L, 0.05 / L)
    v, faces, e = _surface(h, 0.0252)
    W = _weights(h, v, e)
    mats = [0] * len(faces)
    verts = [v]
    n = len(v)
    tips = {}
    for f in ALL:
        nv, nf = _nail(h, f)
        faces += [[i + n for i in q] for q in nf]
        mats += [1] * len(nf)
        tips[f] = range(n, n + len(nv))
        verts.append(nv)
        n += len(nv)
    co = np.vstack(verts) * L

    me = bpy.data.meshes.new(name)
    me.from_pydata(co.tolist(), [], faces)
    me.materials.append(_material(name + "_skin", skin))
    me.materials.append(_material(name + "_nail", nail))
    me.polygons.foreach_set("material_index", mats)
    me.polygons.foreach_set("use_smooth", [True] * len(faces))
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    for g in ["hand"] + [f"{f}{k}" for f in ALL for k in (1, 2, 3)]:
        vg = ob.vertex_groups.new(name=g)
        for i in np.nonzero(W[g] > 0)[0]:
            vg.add([int(i)], float(W[g][i]), "REPLACE")
        if g[-1] == "3":
            vg.add(list(tips[g[:-1]]), 1.0, "REPLACE")
    joints = {f: [Vector(p * L) for p in h.J[f]] for f in ALL}
    return ob, joints


def curl(joints):
    """{finger + "1".."3": axis}; axes are unit Vectors in hand space (that of the joints).

    A positive rotation about the axis closes that bone towards the palm. For a pose
    bone use: axis_bone = bone.matrix_local.to_3x3().inverted() @ axis
    """
    out = {}
    for f, J in joints.items():
        palm = Vector(_palm_dir(f))
        for k in range(3):
            out[f"{f}{k + 1}"] = (J[k + 1] - J[k]).cross(palm).normalized()
    return out
