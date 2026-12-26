# blender -b work/1-assembled.blend -P face.py -> work/2-face.blend : eyeballs, lids, a mouth that opens, expressions as shape keys
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, work, out, char
import bpy, bmesh, math, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
from face_marks import *

O = bpy.data.objects
sc = bpy.context.scene
hd = O['Head']
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
lin = lambda c: [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in (v / 255 for v in c)]


def mat(n, rgb, rough=0.6, spec=0.3, img=None):
    m = bpy.data.materials.new(n)
    m.use_nodes = True
    p = m.node_tree.nodes['Principled BSDF']
    p.inputs['Base Color'].default_value = (*lin(rgb), 1)
    p.inputs['Roughness'].default_value = rough
    p.inputs['Specular IOR Level'].default_value = spec
    if img:
        t = m.node_tree.nodes.new('ShaderNodeTexImage')
        t.image = bpy.data.images.load(img)
        m.node_tree.links.new(t.outputs['Color'], p.inputs['Base Color'])
    return m


def new(n, V, F, m, uv=None, smooth=True):
    me = bpy.data.meshes.new(n)
    me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(map(int, f)) for f in F])
    me.materials.append(m)
    me.polygons.foreach_set('use_smooth', [smooth] * len(F))
    o = O.new(n, me)
    sc.collection.objects.link(o)
    if uv is not None:
        l = me.uv_layers.new(name='UV')
        li = np.empty(len(me.loops), int)
        me.loops.foreach_get('vertex_index', li)
        l.data.foreach_set('uv', np.asarray(uv)[li].astype('f4').ravel())
    return o


for t in hd.data.materials[0].node_tree.nodes:
    if t.type == 'TEX_IMAGE':
        t.image = bpy.data.images.load(work('head-face.png'))
v0 = np.array([v.co for v in hd.data.vertices])
BV = BVHTree.FromPolygons([tuple(v) for v in v0], [tuple(p.vertices) for p in hd.data.polygons])


def front(x, z, d=None):
    h = BV.ray_cast(Vector((float(x), -0.5, float(z))), Vector((0, 1, 0)))[0]
    return h.y if h else np.nan


gx = np.arange(-0.11, 0.1101, 0.002)
gz = np.arange(1.27, 1.53, 0.002)
Y0 = np.array([[front(x, z) for z in gz] for x in gx])
Y0 = np.where(np.isnan(Y0), 0, Y0)


def Yf(x, z, A=Y0):
    i = np.clip((np.asarray(x) - gx[0]) / 0.002, 0, len(gx) - 1.001)
    j = np.clip((np.asarray(z) - gz[0]) / 0.002, 0, len(gz) - 1.001)
    a, b = (i.astype(int), j.astype(int))
    u, v = (i - a, j - b)
    return A[a, b] * (1 - u) * (1 - v) + A[a + 1, b] * u * (1 - v) + A[a, b + 1] * (1 - u) * v + A[a + 1, b + 1] * u * v


def blur(A, n):
    for _ in range(n):
        A = (
            np.pad(A, 1, mode='edge')[:-2, 1:-1]
            + np.pad(A, 1, mode='edge')[2:, 1:-1]
            + np.pad(A, 1, mode='edge')[1:-1, :-2]
            + np.pad(A, 1, mode='edge')[1:-1, 2:]
            + 4 * A
        ) / 8
    return A


Ys = blur(Y0, 10)
# ---- cuts
bm = bmesh.new()
bm.from_mesh(hd.data)
lay = bm.verts.layers.int.new('side')


# split faces exactly along fn(co)=0; returns nothing, vertices on the line get fn=0
def cut(fn, pick):
    bm.verts.ensure_lookup_table()
    val = {}
    E = set()
    fs = [f for f in bm.faces if pick(f)]
    for f in fs:
        for v in f.verts:
            if v not in val:
                val[v] = fn(v.co)
            if abs(val[v]) < 0.00012:
                val[v] = 0.0
        for e in f.edges:
            E.add(e)
    nv = set((v for v in val if val[v] == 0.0))
    for e in list(E):
        a, b = e.verts
        if val[a] * val[b] < 0:
            t = val[a] / (val[a] - val[b])
            _, n = bmesh.utils.edge_split(e, a, t)
            val[n] = 0.0
            nv.add(n)
    fs = [f for v in nv for f in v.link_faces]
    for f in set(fs):
        q = [v for v in f.verts if v in nv]
        if len(q) == 2 and (not any((set(e.verts) == set(q) for e in f.edges))):
            bmesh.utils.face_split(f, q[0], q[1])
    return (nv, val)


# hidden inner wall of the scan: faces nothing outside can see (keep only large connected interior shells)
n_ray = 96
idx_r = np.arange(n_ray, dtype=float) + 0.5
phi_r = np.arccos(1 - 2 * idx_r / n_ray)
th_r = np.pi * (1 + 5 ** 0.5) * idx_r
RD = [Vector((np.sin(p) * np.cos(t), np.sin(p) * np.sin(t), np.cos(p))) for p, t in zip(phi_r, th_r)]
raw_kill = set()
for f in bm.faces:
    m = f.calc_center_median()
    nn = f.normal
    o_ = m + nn * 0.0004
    for d in RD:
        d = d if d.dot(nn) > 0 else -d
        if BV.ray_cast(o_, d)[0] is None:
            break
    else:
        raw_kill.add(f)
kill = []
seen_k = set()
for f in raw_kill:
    if f in seen_k:
        continue
    comp = []
    st_k = [f]
    seen_k.add(f)
    while st_k:
        cur_f = st_k.pop()
        comp.append(cur_f)
        for e in cur_f.edges:
            for nb in e.link_faces:
                if nb in raw_kill and nb not in seen_k:
                    seen_k.add(nb)
                    st_k.append(nb)
    if len(comp) >= 100:
        kill.extend(comp)
print('inner wall faces', len(kill), 'of', len(bm.faces), '(raw', len(raw_kill), ')')
bmesh.ops.delete(bm, geom=kill, context='FACES')
EY = {}
for s, e in EYE.items():
    L = w2(smooth_loop(e))
    c = (L.min(0) + L.max(0)) / 2
    q = L - c
    a = np.arctan2(q[:, 1], q[:, 0])
    i = np.argsort(a)
    a, r = (a[i], np.hypot(*q[i].T))
    f = lambda x, z, c=c, a=a, r=r: np.hypot(x - c[0], z - c[1]) - np.interp(
        np.arctan2(z - c[1], x - c[0]), a, r, period=2 * np.pi
    )
    # ball: sphere through the painted eye
    g = np.array(
        [
            (x, z)
            for x in np.arange(-0.024, 0.0241, 0.0015) + c[0]
            for z in np.arange(-0.016, 0.0161, 0.0015) + c[1]
            if f(x, z) < -0.0005
        ]
    )
    P = np.c_[g[:, 0], Yf(g[:, 0], g[:, 1]), g[:, 1]]
    A = np.c_[2 * P, np.ones(len(P))]
    x_ = np.linalg.lstsq(A, (P**2).sum(1), rcond=None)[0]
    Rf = math.sqrt(x_[3] + (x_[:3] ** 2).sum())
    print('EYE', s, 'fit radius', round(Rf, 4), 'centre', x_[:3].round(4), 'half width', np.ptp(L[:, 0]) / 2)
    Rb = min(max(Rf, 0.0245), 0.0275)
    C = np.array([c[0], 0, c[1]])
    C[1] = np.mean(P[:, 1] + np.sqrt(np.maximum(Rb**2 - (P[:, 0] - c[0]) ** 2 - (P[:, 2] - c[1]) ** 2, 0)))
    d = np.linalg.norm(P - C, axis=1) - Rb
    print('   ball', Rb, 'off skin mm', (d * 1000).min().round(2), (d * 1000).max().round(2))
    EY[s] = dict(L=L, c=c, f=f, C=C, R=Rb)
    pick = lambda F, f=f, c=c: (
        lambda m: abs(m.x - c[0]) < 0.034 and abs(m.z - c[1]) < 0.024 and (m.y < -0.05) and (F.normal.y < 0.1)
    )(F.calc_center_median())
    nv, val = cut(lambda co: float(f(co.x, co.z)), pick)
    kill = [
        F
        for F in bm.faces
        if pick(F)
        and all((v in val or abs(f(v.co.x, v.co.z)) < 0.02 for v in F.verts))
        and (f(F.calc_center_median().x, F.calc_center_median().z) < 0)
    ]
    bmesh.ops.delete(bm, geom=kill, context='FACES')
    print('   removed', len(kill))
    # rim folds back towards the ball
    ed = [
        e_
        for e_ in bm.edges
        if e_.is_boundary and abs(e_.verts[0].co.x - c[0]) < 0.03 and (abs(e_.verts[0].co.z - c[1]) < 0.02)
    ]
    ex = bmesh.ops.extrude_edge_only(bm, edges=ed)
    for v in [v for v in ex['geom'] if isinstance(v, bmesh.types.BMVert)]:
        dl = (Vector(C) - v.co).normalized() * 0.003
        v.co += dl
        for l in bm.verts.layers.shape.values():
            v[l] = v[l] + dl
M = w2(np.array(MOUTH))
mi = np.argsort(M[:, 0])
M = M[mi]
XL, XR = (M[0, 0], M[-1, 0])
W = (XR - XL) / 2
XC = (XL + XR) / 2
from numpy.polynomial import polynomial as pl

cf = pl.polyfit(M[:, 0] - XC, M[:, 1], 4)


def line(x):
    x = np.asarray(x, float) - XC
    xx = np.clip(x, -W, W)
    return pl.polyval(xx, cf) + (x - xx) * pl.polyval(xx, pl.polyder(cf)) * 0.4


ZL_m = float(line(XC))
inner_m = [
    f
    for f in bm.faces
    if (
        lambda m: abs(m.x - XC) < W * 1.15
        and abs(m.z - ZL_m) < W * 0.95
        and -0.05 > m.y > float(Yf(m.x, m.z)) + 0.004
    )(f.calc_center_median())
]
if inner_m:
    print('inner mouth faces removed', len(inner_m))
    bmesh.ops.delete(bm, geom=inner_m, context='FACES')
pick = lambda F: (
    lambda m: XL - 0.004 < m.x < XR + 0.004 and abs(m.z - line(m.x)) < 0.006 and (m.y < -0.05) and (F.normal.y < 0.3)
)(F.calc_center_median())
nv, val = cut(lambda co: float(co.z - line(co.x)), pick)
on = {v for v in nv if v.is_valid}
ed = [
    e
    for e in bm.edges
    if e.verts[0] in on and e.verts[1] in on and (XL < e.verts[0].co.x < XR) and (XL < e.verts[1].co.x < XR)
]
bmesh.ops.split_edges(bm, edges=ed)
print('mouth edge pieces', len(ed), 'half width', round(W, 4))
be = [
    e
    for e in bm.edges
    if e.is_boundary
    and XL - 0.002 < e.verts[0].co.x < XR + 0.002
    and (abs(e.verts[0].co.z - line(e.verts[0].co.x)) < 0.0004)
    and (e.verts[0].co.y < -0.05)
]
side = {}
for e in be:
    f = e.link_faces[0]
    m = f.calc_center_median()
    u = 1 if m.z > line(m.x) else -1
    for v in e.verts:
        side[v] = side.get(v, 0) + u
for v, u in side.items():
    v[lay] = int(np.sign(u))
cur = be
# lips roll inwards
for dy, dz in ((0.0022, 0.001), (0.0035, -0.001), (0.004, -0.0025)):
    ex = bmesh.ops.extrude_edge_only(bm, edges=cur)['geom']
    for v in [v for v in ex if isinstance(v, bmesh.types.BMVert)]:
        k = max(0, 1 - ((v.co.x - XC) / W) ** 2) ** 0.5
        dl = Vector((0, dy * (0.35 + 0.65 * k), -dz * k * 0 if False else -dz * k * v[lay] * -1 * 0))
        v.co += dl
        for l in bm.verts.layers.shape.values():
            v[l] = v[l] + dl
    DK = globals().setdefault('DK', [])
    DK += [
        f
        for f in ex
        if isinstance(f, bmesh.types.BMFace) and (dy > 0.003 or abs(f.calc_center_median().x - XC) > 0.8 * W)
    ]
    cur = [e for e in ex if isinstance(e, bmesh.types.BMEdge)]
hd.data.materials.append(mat('LipInside', (96, 34, 32), 0.6, 0.3))
for f in DK:
    f.material_index = 1
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
bm.verts.index_update()
SD = np.array([v[lay] for v in bm.verts])
bm.to_mesh(hd.data)
bm.free()
me = hd.data
n = len(me.vertices)
V = np.empty(n * 3)
me.vertices.foreach_get('co', V)
V = V.reshape(-1, 3)
me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
# ---- expressions: movements across the face, kept on its surface
G = lambda x, z, cx, cz, sx, sz: np.exp(-(((x - cx) / sx) ** 2) - ((z - cz) / sz) ** 2)
ZL = float(line(XC))
CR = np.array([XR, float(line(XR))])
CL = np.array([XL, float(line(XL))])
CHIN = 1.307


# returns dx,dy,dz ; k = amounts, in half mouth widths
def field(x, y, z, side, k):
    ln = line(x)
    d = z - ln
    up = np.where(side != 0, side > 0, d > 0)
    a = np.sqrt(np.clip(1 - ((x - XC) / W) ** 2, 0, 1))
    dep = np.abs(d)
    fr = ss(-0.03, -0.075, y)
    dx = np.zeros_like(x)
    dy = np.zeros_like(x)
    dz = np.zeros_like(x)
    lo = (
        (a * (1 - ss(0, 0.75 * W, dep)) + (1 - ss(1.15 * W, 2.35 * W, np.abs(x - XC))) * ss(0, 0.75 * W, dep))
        * ~up
        * (1 - 0.35 * ss(ZL - 0.6 * W, CHIN, z) * 0)
    )
    jaw = k.get('jaw', 0)
    dz -= jaw * W * lo
    dy += 0.22 * jaw * W * lo * ss(0.2 * W, 1.4 * W, dep)
    ul = a * (1 - ss(0, 0.62 * W, dep)) * up
    dz += k.get('uy', 0) * W * ul
    ll = a * (1 - ss(0, 0.55 * W, dep)) * ~up
    dz -= k.get('ly', 0) * W * ll
    for sg, c in ((1, CR), (-1, CL)):
        m = k.get('one', 0)
        f = 1 if not m else 1 if m == sg else 0.15
        g = G(x, z, c[0], c[1], 0.62 * W, 0.55 * W)
        g = np.maximum(g, 0)
        dx += sg * k.get('cx', 0) * W * g * f
        dz += k.get('cy', 0) * W * g * f
        ch = G(x, z, XC + sg * 1.35 * W, ZL + 1.15 * W, 0.75 * W, 0.55 * W)
        dz += k.get('ck', 0) * 0.1 * W * ch * f
        dy -= k.get('ck', 0) * 0.055 * W * ch * f
    nar = k.get('nar', 0)
    dx -= nar * (x - XC) * (1 - ss(0.8 * W, 1.9 * W, np.abs(x - XC))) * np.exp(-((d / (0.7 * W)) ** 2))
    pr = k.get('pr', 0)
    dy -= pr * W * np.exp(-(((x - XC) / (0.75 * W)) ** 2) - (d / (0.45 * W)) ** 2)
    mid = k.get('mid', 0)
    dz += mid * W * np.exp(-(((x - XC) / (0.55 * W)) ** 2) - (d / (0.4 * W)) ** 2)
    for s_, sg in (('L', 1), ('R', -1)):
        b = w2(BROW[s_])
        u = (x - b[0]) * sg
        q = (
            np.exp(-(((z - b[1]) / np.where(z > b[1], 0.0125, 0.0125)) ** 2) * 1.0)
            * (1 - ss(0.024, 0.04, u))
            * (1 - ss(0.03, 0.044, -u))
        )
        inn = 1 - ss(-0.026, 0.01, u)
        out = ss(-0.005, 0.024, u)
        f = k.get('b' + s_, 1)
        dz += q * f * (k.get('bu', 0) + k.get('bi', 0) * inn + k.get('bo', 0) * out) * W
        dx += -sg * q * f * k.get('bx', 0) * W * inn
    # skin under and over the eye
    for s_, ey in EY.items():
        c = ey['c']
        dz += k.get('eu', 0) * W * G(x, z, c[0], c[1] - 0.017, 0.02, 0.008)
    return (dx * fr, dy * fr, dz * fr)


# corner and brow amounts for 'BigSmile' and 'BrowsUp' come from the user's own photos (landmarks.json)
KEYS = CFG['face']['expressions']


def disp(P, side, k):
    x, y, z = P.T
    dx, dy, dz = field(x, y, z, side, k)
    m = np.abs(dx) + np.abs(dz) > 1e-07
    yy = np.where(m, Yf(x + dx, z + dz, Ys) - Yf(x, z, Ys), 0)
    lim = 0.004
    yy = np.clip(yy, -lim, lim)
    return np.stack([dx, dy + yy, dz], 1)


sk = me.shape_keys.key_blocks
for nme, k in KEYS.items():
    D = disp(V, SD, k)
    D[np.abs(D).max(1) < 2e-05] = 0
    b = hd.shape_key_add(name=nme, from_mix=False)
    b.data.foreach_set('co', (V + D).astype('f4').ravel())
    b.value = 0
# ---- eyeballs, lids, lashes
eyeM = mat('Eye', (240, 240, 240), 0.12, 0.6, work('eye.png'))
lidM = mat('Lid', (158, 93, 58), 0.62, 0.3, work('lid.png'))
lidL = lidM
lash = mat('Lash', (22, 16, 14), 0.7)
info = {}
for s, e in EY.items():
    C, Rf = (e['C'], e['R'])
    Rb = Rf - 0.0024
    Rl = Rf - 0.0008
    sg = 1 if s == 'L' else -1
    n = 40
    m = 28
    V_ = []
    uv = []
    F = []
    # ball, pole forward, cornea slightly raised
    for j in range(m + 1):
        t = math.pi * j / m
        for i in range(n):
            p = 2 * math.pi * i / n
            d = np.array([math.sin(t) * math.cos(p), -math.cos(t), math.sin(t) * math.sin(p)])
            V_.append(C + d * Rb)
            r = math.sin(t) if t < math.pi / 2 else 1
            uv.append((0.5 + 0.5 * r * math.cos(p), 0.5 + 0.5 * r * math.sin(p)))
    F = [
        (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(m) for i in range(n)
    ]
    ob = new('Eye' + s, V_, F, eyeM, uv)
    # a small highlight that stays put on the ball
    hl = []
    hd_ = []
    el = e['L']
    up = max(
        (
            (
                math.asin(min(1, (z - C[2]) / math.sqrt(max(Rl**2 - (x - C[0]) ** 2, 1e-09))))
                if abs(z - C[2]) < math.sqrt(max(Rl**2 - (x - C[0]) ** 2, 1e-09))
                else 0
            )
            for (x, z) in el
            if abs(x - C[0]) < 0.01
        )
    )
    dn = min((math.asin((z - C[2]) / math.sqrt(Rl**2 - (x - C[0]) ** 2)) for (x, z) in el if abs(x - C[0]) < 0.01))
    print('   opening', s, round(math.degrees(up)), round(math.degrees(dn)))
    info[s] = (C, Rb, up, dn)
    for nm, th, di, mt in (('LidUp', up - math.radians(5.0), 1, lidM), ('LidLow', dn - math.radians(4), -1, lidL)):
        nb, na = (44, 20)
        B_ = np.linspace(-math.radians(86), math.radians(86), nb)
        AA = np.linspace(0, math.radians(95), na)
        P = [
            C + Rl * np.array([math.sin(b), -math.cos(b) * math.cos(th + di * a), math.cos(b) * math.sin(th + di * a)])
            for a in AA
            for b in B_
        ]
        F = [
            (j * nb + i, j * nb + i + 1, (j + 1) * nb + i + 1, (j + 1) * nb + i)
            for j in range(na - 1)
            for i in range(nb - 1)
        ]
        F = [f if di > 0 else f[::-1] for f in F]
        closed = up - math.radians(5) - (dn + 0.12) if di > 0 else 0
        PC = np.array(P) - C
        ca, sa = (math.cos(closed), math.sin(closed))
        PC = C + np.stack([PC[:, 0], PC[:, 1] * ca - PC[:, 2] * sa, PC[:, 1] * sa + PC[:, 2] * ca], 1)
        UVl = np.stack([(PC[:, 0] / PX + 750 - 350) / 800, 1 - (750 - (PC[:, 2] - CZ) / PX - LID_Y0) / 320], 1).clip(
            0.002, 0.998
        )
        lo = new(nm + s, P, F, mt, UVl)
        lo.data.flip_normals() if Vector(lo.data.polygons[len(F) // 4 * 0 + nb // 2].normal).y > 0 else None
        if di > 0:
            E = []
            k = 8
            Q = []
            for b in np.linspace(-math.radians(78), math.radians(78), 60):
                c0 = C + (Rl + 0.0003) * np.array(
                    [math.sin(b), -math.cos(b) * math.cos(th), math.cos(b) * math.sin(th)]
                )
                r = 0.00125 * (1 - 0.45 * (abs(b) / math.radians(78)) ** 2) * (1.0 + 0.25 * sg * math.sin(b))
                nr = (c0 - C) / np.linalg.norm(c0 - C)
                t2 = np.array([0, math.sin(th), math.cos(th)])
                Q += [
                    c0 + r * (nr * math.cos(a) * 1.0 + t2 * math.sin(a) * 1.1) for a in np.arange(k) * 2 * math.pi / k
                ]
            F = [
                (j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i)
                for j in range(59)
                for i in range(k)
            ]
            new('Lash' + s, Q, F, lash)
# ---- inside of the mouth
inM = mat('MouthInside', (74, 20, 22), 0.75, 0.2)
tooth = mat('Teeth', (238, 234, 224), 0.25, 0.5)
ton = mat('Tongue', (190, 84, 84), 0.45, 0.4)
yl = lambda x: Yf(x, line(x))
y0 = float(yl(XC))
ng = 26
P = []
uvs = []
for j in range(ng):
    for i in range(ng):
        u, v = (-1 + 2 * i / (ng - 1), -1 + 2 * j / (ng - 1))
        x = XC + u * W * 1.02 * math.sqrt(1 - v * v / 2)
        z = ZL - 0.42 * W + v * W * 0.95 * math.sqrt(1 - u * u / 2) + 0.18 * W * u * u
        r = min(1, math.hypot(u * math.sqrt(1 - v * v / 2), v * math.sqrt(1 - u * u / 2)))
        P.append((x, float(Yf(x, z, Ys)) + 0.006 + 0.034 * max(0, 1 - r**2.4) ** 0.6, z))
bag = new(
    'MouthBag',
    P,
    [
        (j * ng + i, j * ng + i + 1, (j + 1) * ng + i + 1, (j + 1) * ng + i)
        for j in range(ng - 1)
        for i in range(ng - 1)
    ],
    inM,
)


def teeth(nm, z0, z1, w, back, cnt, di):
    P = []
    F = []
    N = cnt * 10 + 1
    prof = [(0, 0.0), (0.12, -0.0009), (0.5, -0.0012), (0.88, -0.0008), (1, 0.0006), (1.0, 0.003)]
    for i in range(N):
        u = -1 + 2 * i / (N - 1)
        ph = i % 10 / 10
        gr = 0.0009 * max(0, 1 - abs(ph - (1 if ph > 0.5 else 0)) / 0.16) if 0 < i < N - 1 else 0.0009
        x = XC + u * w
        yb = y0 + back + 0.78 * (u * w) ** 2 / 0.032
        ed = 0.0006 * max(0, 1 - abs(ph - (1 if ph > 0.5 else 0)) / 0.22)
        for t, o in prof:
            zz = z0 + (z1 - z0) * t + 0.17 * (x - XC) ** 2 / W - di * ed * (t > 0.8)
            P.append((x, yb + o + gr, zz))
    k = len(prof)
    F = [(i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1) for i in range(N - 1) for j in range(k - 1)]
    return new(nm, P, F, tooth)


teeth('TeethUp', ZL + 0.0125, ZL - 0.0002, 0.98 * W, 0.0072, 10, -1)
teeth('TeethLow', ZL - 0.0095, ZL - 0.001, 0.86 * W, 0.0098, 10, 1)
P = []
n, m = (20, 14)
for j in range(m + 1):
    t = math.pi * j / m
    for i in range(n):
        p = 2 * math.pi * i / n
        q = np.array([math.sin(t) * math.cos(p), -math.cos(t), math.sin(t) * math.sin(p)])
        P.append(
            (
                XC + q[0] * 0.62 * W,
                y0 + 0.0225 + q[1] * 0.0125,
                ZL - 0.0085 + q[2] * 0.0066 - 0.0015 * math.exp(-((q[0] / 0.15) ** 2)) * (q[2] > 0),
            )
        )
new(
    'Tongue',
    P,
    [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(m) for i in range(n)],
    ton,
)
# these follow the jaw
for nm, kf in (('MouthBag', None), ('TeethUp', 0), ('TeethLow', 1), ('Tongue', 0.5)):
    o = O[nm]
    q = np.array([v.co for v in o.data.vertices])
    o.shape_key_add(name='Basis')
    for key, k in KEYS.items():
        j = k.get('jaw', 0)
        nar = k.get('nar', 0)
        if not j and not (nm == 'TeethUp' and nar) and nm != 'MouthBag':
            continue
        d = np.zeros_like(q)
        if nm == 'TeethUp':
            d[:, 0] = -0.35 * nar * (q[:, 0] - XC)
            d[:, 1] = 0.003 * nar * np.abs(q[:, 0] - XC) / W
        elif kf:
            d[:, 2] = -j * W * kf - k.get('ly', 0) * W * 0.4
            d[:, 1] = 0.25 * j * W
            if nm == 'TeethLow':
                skin_y = Yf(q[:, 0], q[:, 2] + d[:, 2], Ys)
                low = (q[:, 2] + d[:, 2]) < (ZL - 0.0025)
                d[:, 1] = np.where(low, np.maximum(d[:, 1], skin_y + 0.003 - q[:, 1]), d[:, 1])
        else:
            d = disp(
                q,
                np.where(q[:, 2] > line(q[:, 0]), 1, -1),
                {a: b for (a, b) in k.items() if a in ('jaw', 'cx', 'cy', 'nar')},
            )
            d[:, 1] = np.maximum(d[:, 1], 0)
        b = o.shape_key_add(name=key, from_mix=False)
        b.data.foreach_set('co', (q + d).astype('f4').ravel())
        b.value = 0
np.savez(
    work('eyes.npz'),
    **{f'{s}_{k}': v for (s, (C, Rb, up, dn)) in info.items() for (k, v) in (('C', C), ('up', up), ('dn', dn))},
)
bpy.ops.wm.save_as_mainfile(filepath=work('2-face.blend'))
print('FACE done', len(V), 'head points', list(sk.keys()))
