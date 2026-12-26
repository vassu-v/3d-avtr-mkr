# blender -b work/2-face.blend -P rig.py [-- Walk,Wave] : skeleton, skin weights, movements -> work/3-rigged.blend
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, HEAD_K, is_hair, on_head, work, out, char
import bpy, math, numpy as np
from mathutils import Vector, Quaternion, Matrix

O = bpy.data.objects
sc = bpy.context.scene
FPS = 30
sc.render.fps = FPS
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
unit = lambda a: np.asarray(a, float) / np.linalg.norm(a)
G_ = CFG['arm']
LG = CFG['legs']
vec = lambda a: np.array(a, float)
S = vec(G_['shoulder'])
W = vec(G_['wrist'])
AX = unit(W - S)
AL = np.linalg.norm(W - S)
UA = G_['upper_length']
E = S + AX * UA
HP, KN, AN, BALL, TIP = (vec(LG[k]) for k in ('hip', 'knee', 'ankle', 'ball', 'toe'))
EI = np.load(work('eyes.npz'))
A = np.load(work('arm.npz'))
FN = ('index', 'middle', 'ring', 'little', 'thumb')
JT = {f: A['j_' + f] for f in FN}
# ---- bones
ad = bpy.data.armatures.new('Rig')
rig = O.new('Rig', ad)
sc.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode='EDIT')
eb = ad.edit_bones
REST = {}


def bone(n, a, b, p=None, roll=None):
    e = eb.new(n)
    e.head = Vector(a)
    e.tail = Vector(b)
    e.parent = eb[p] if p else None
    if roll is not None:
        e.align_roll(Vector(roll))


bone('root', (0, 0, 0), (0, 0, 0.12))
bone('hips', (0, -0.012, 0.76), (0, -0.012, 0.86), 'root')
bone('spine', (0, -0.012, 0.88), (0, -0.01, 1.02), 'hips')
bone('chest', (0, -0.008, 1.03), (0, 0, 1.2), 'spine')
bone('neck', (0, 0.008, 1.245), (0, 0.008, 1.305), 'chest')
bone('head', (0, 0.008, 1.315), (0, 0.008, 1.58), 'neck')
for sd, sg in (('.L', 1), ('.R', -1)):
    m = np.array([sg, 1, 1])
    bone('shoulder' + sd, np.array([0.035, 0.006, 1.222]) * m, S * m, 'chest')
    bone('upperarm' + sd, S * m, E * m, 'shoulder' + sd, (0, -1, 0))
    bone('forearm' + sd, E * m, W * m, 'upperarm' + sd, (0, -1, 0))
    bone('hand' + sd, W * m, (W + AX * 0.075) * m, 'forearm' + sd, (0, -1, 0))
    bone('twist' + sd, (E + (W - E) * 0.45) * m, W * m, 'forearm' + sd, (0, -1, 0))
    bone('string1' + sd, np.array([0.066, -0.128, 1.222]) * m, np.array([0.068, -0.134, 1.15]) * m, 'chest')
    bone('string2' + sd, np.array([0.068, -0.134, 1.15]) * m, np.array([0.069, -0.139, 1.06]) * m, 'string1' + sd)
    C = EI[sd[1] + '_C']
    [bone(n + sd, C, C + np.array([0, -0.03, 0]), 'head', (0, 0, 1)) for n in ('eye', 'lidup', 'lidlow')]
    for f in FN:
        for k in range(3):
            bone(f'{f}{k + 1}{sd}', JT[f][k] * m, JT[f][k + 1] * m, (f'{f}{k}' if k else 'hand') + sd)
    bone('thigh' + sd, HP * m, KN * m, 'hips')
    bone('shin' + sd, KN * m, AN * m, 'thigh' + sd)
    bone('foot' + sd, AN * m, BALL * m, 'shin' + sd)
    bone('toe' + sd, BALL * m, TIP * m, 'foot' + sd)
# bones moved by physics: speed in Hz, damping, how far 1 g pushes the tip, limit, and a direction it may not go against
JIG = {}
for n, q in CFG['physics'].items():
    if q['parent'] == 'head':
        q = dict(q, root=on_head(q['root']), tip=on_head(q['tip']))
    bone(n, q['root'], q['tip'], q['parent'])
    JIG[n] = dict(p=q['parent'], hz=q['speed'], z=q['damping'], gain=q['push'], lim=q['limit'], out=q.get('outward'))
bone('cap', (0, 0, 1.47), (0, 0, 1.56), 'head')
bpy.ops.object.mode_set(mode='OBJECT')
B = ad.bones
names = [b.name for b in B]
ix = {n: i for (i, n) in enumerate(names)}
# ---- weights by position
fld = np.load(work('fields.npz'))
LO = fld['lo'].astype(float) if 'lo' in fld else np.array([-0.42, -0.24, 0.7])
hh = 0.004


def at(f, P):
    q = (P - LO) / hh
    q = np.clip(q, 0, np.array(f.shape) - 1.001)
    i = q.astype(int)
    t = q - i
    o = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                o = o + f[i[:, 0] + a, i[:, 1] + b, i[:, 2] + c] * np.where(a, t[:, 0], 1 - t[:, 0]) * np.where(
                    b, t[:, 1], 1 - t[:, 1]
                ) * np.where(c, t[:, 2], 1 - t[:, 2])
    return o


# share of hips, spine, chest by height
def trunk(P, w):
    z = P[:, 2]
    a = ss(0.83, 0.95, z)
    b = ss(0.96, 1.1, z)
    w[:, ix['hips']] = 1 - a
    w[:, ix['spine']] = a * (1 - b)
    w[:, ix['chest']] = a * b


def armt(P):
    return (np.c_[np.abs(P[:, 0]), P[:, 1:]] - S) @ AX


# am: arm share
def put(w, am, P, handramp=None):
    t = armt(P)
    fo = ss(UA - 0.042, UA + 0.042, t)
    L = P[:, 0] > 0
    for sd, m in (('.L', L), ('.R', ~L)):
        w[m] *= (1 - am[m])[:, None]
        w[m, ix['upperarm' + sd]] += (am * (1 - fo))[m]
        w[m, ix['forearm' + sd]] += (am * fo)[m]


# the loose lower part sways
def cloth(P, w, kind):
    z = P[:, 2]
    f = 0.62 * ss(0.985, 0.9, z) * (1 - ss(0.862, 0.835, z)) if kind == 'hoodie' else 0.6 * ss(0.965, 0.835, z)
    f = f * (np.abs(P[:, 0]) < 0.2) * (armt(P) * (np.abs(P[:, 0]) > 0.17) < 0.3)
    fr = ss(0.045, -0.045, P[:, 1])
    l = ss(-0.05, 0.05, P[:, 0])
    w = w * (1 - f)[:, None]
    w[:, ix['clothFL']] += f * fr * l
    w[:, ix['clothFR']] += f * fr * (1 - l)
    w[:, ix['clothB']] += f * (1 - fr)
    return w


# the far half of the forearm follows the twist bone, so a turned wrist does not pinch
def split(P, w):
    k = ss(UA + 0.045, AL - 0.025, armt(P))
    for sd, m in (('.L', P[:, 0] > 0), ('.R', P[:, 0] <= 0)):
        f = w[m, ix['forearm' + sd]]
        w[m, ix['twist' + sd]] += f * k[m]
        w[m, ix['forearm' + sd]] = f * (1 - k[m])
    return w


def garment(P, tor, slv):
    w = np.zeros((len(P), len(names)))
    trunk(P, w)
    ax = np.abs(P[:, 0])
    sh = ss(0.035, 0.135, ax) * ss(1.08, 1.21, P[:, 2]) * 0.75
    for sd, m in (('.L', P[:, 0] > 0), ('.R', P[:, 0] <= 0)):
        c = w[m, ix['chest']]
        w[m, ix['shoulder' + sd]] = c * sh[m]
        w[m, ix['chest']] = c * (1 - sh[m])
    am = ss(-0.01, 0.036, at(tor, P) - at(slv, P)) * ss(-0.03, 0.06, armt(P))
    put(w, am, P)
    return split(P, w)


def smooth(o, w, n):
    e = np.array([tuple(x.vertices) for x in o.data.edges])
    c = np.bincount(e.ravel(), minlength=len(w))[:, None] + 1e-09
    for _ in range(n):
        s = np.zeros_like(w)
        np.add.at(s, e[:, 0], w[e[:, 1]])
        np.add.at(s, e[:, 1], w[e[:, 0]])
        w = 0.5 * w + 0.5 * s / c
    return w


def legs(P):
    w = np.zeros((len(P), len(names)))
    z = P[:, 2]
    ax = np.abs(P[:, 0])
    hipl = 0.735 - 0.55 * np.clip(ax - 0.09, -0.09, 0.12) * 0
    th = ss(0.775, 0.6, z + 0.35 * (ax - 0.1))
    kn = ss(KN[2] + 0.075, KN[2] - 0.075, z)
    l = ss(-0.022, 0.022, P[:, 0])
    w[:, ix['hips']] = 1 - th
    for sd, m in (('.L', l), ('.R', 1 - l)):
        w[:, ix['thigh' + sd]] = th * m * (1 - kn)
        w[:, ix['shin' + sd]] = th * m * kn
    return w


def foot(P):
    w = np.zeros((len(P), len(names)))
    for sd, sg in (('.L', 1), ('.R', -1)):
        m = P[:, 0] * sg > 0
        q = P[m]
        d = unit((TIP - BALL) * [1, 1, 0]) * [sg, 1, 1]
        toe = ss(-0.022, 0.022, (q - BALL * [sg, 1, 1]) @ d)
        shin = ss(0.105, 0.135, q[:, 2])
        w[m, ix['toe' + sd]] = toe * (1 - shin)
        w[m, ix['foot' + sd]] = (1 - toe) * (1 - shin)
        w[m, ix['shin' + sd]] = shin
    return w


def headw(P):
    w = np.zeros((len(P), len(names)))
    z = P[:, 2] + 0.28 * np.clip(P[:, 1] - 0.0, -0.08, 0.05)
    a = ss(1.235, 1.275, z)
    b = ss(1.275, 1.345, z)
    w[:, ix['chest']] = 1 - a
    w[:, ix['neck']] = a * (1 - b)
    w[:, ix['head']] = a * b
    return w


def co(o):
    v = np.empty(len(o.data.vertices) * 3)
    o.data.vertices.foreach_get('co', v)
    return v.reshape(-1, 3)


# copy weights from the nearest points of a garment
def near(P, Q, w):
    from mathutils.kdtree import KDTree

    k = KDTree(len(Q))
    [k.insert(q, i) for (i, q) in enumerate(Q)]
    k.balance()
    out = np.zeros((len(P), w.shape[1]))
    for i, p in enumerate(P):
        for _, j, d in k.find_n(p, 4):
            out[i] += w[j] / (d + 0.002)
    return out / out.sum(1, keepdims=True)


def bind(o, w, smoothn=0):
    if smoothn:
        w = smooth(o, w, smoothn)
    top = np.argsort(-w, 1)[:, :4]
    k = np.zeros_like(w)
    np.put_along_axis(k, top, np.take_along_axis(w, top, 1), 1)
    k[k < 0.004] = 0
    k /= k.sum(1, keepdims=True)
    o.vertex_groups.clear()
    for j in np.nonzero(k.sum(0))[0]:
        g = o.vertex_groups.new(name=names[j])
        v = np.round(k[:, j], 3)
        for x in np.unique(v):
            if x > 0:
                g.add(np.nonzero(v == x)[0].tolist(), float(x), 'REPLACE')
    o.parent = rig
    m = o.modifiers.new('Rig', 'ARMATURE')
    m.object = rig
    return k


WT = {}
for n, t_, s_ in (('Tee', 'tT', 'sT'), ('Hoodie', 'tH', 'sH')):
    PG = co(O[n])
    gw = smooth(O[n], garment(PG, fld[t_], fld[s_]), 6)
    WT[n] = bind(O[n], cloth(PG, gw, n.lower()))
bind(O['TeeTrim'], near(co(O['TeeTrim']), co(O['Tee']), WT['Tee']))
HQ = co(O['Hoodie'])
for n in ('Rib', 'Pocket', 'Strings', 'Metal', 'ZipTape', 'Lining'):
    P = co(O[n])
    w = near(P, HQ, WT['Hoodie'])
    # drawstrings hang from their own bones
    if n in ('Strings', 'Metal'):
        ax = np.abs(P[:, 0])
        m = (ax > 0.052) & (ax < 0.085) & (P[:, 2] > 1.045) & (P[:, 2] < (1.3 if n == 'Strings' else 1.1))
        a = ss(1.232, 1.205, P[:, 2])
        b = ss(1.165, 1.135, P[:, 2])
        for sd, q in (('.L', m & (P[:, 0] > 0)), ('.R', m & (P[:, 0] < 0))):
            w[q] *= (1 - a[q])[:, None]
            w[q, ix['string1' + sd]] += (a * (1 - b))[q]
            w[q, ix['string2' + sd]] += (a * b)[q]
    bind(O[n], w)


def splitR(P, w):
    k = ss(UA + 0.045, AL - 0.025, armt(P))
    f = w[:, ix['forearm.R']].copy()
    w[:, ix['twist.R']] += f * k
    w[:, ix['forearm.R']] = f * (1 - k)
    return w


TQ = co(O['Tee'])
PARM = co(O['ArmL'])


# drop the part of the arm that is always inside the sleeve
def trim(o, t, t0):
    import bmesh

    b = bmesh.new()
    b.from_mesh(o.data)
    b.verts.ensure_lookup_table()
    bmesh.ops.delete(b, geom=[v for v in b.verts if t[v.index] < t0], context='VERTS')
    b.to_mesh(o.data)
    b.free()


# T-shirt collar seen in the open neck of the hoodie
def subset(src, name, f):
    import bmesh

    o = O[src].copy()
    o.data = O[src].data.copy()
    o.name = name
    sc.collection.objects.link(o)
    b = bmesh.new()
    b.from_mesh(o.data)
    bmesh.ops.delete(b, geom=[v for v in b.verts if not f(v.co)], context='VERTS')
    b.to_mesh(o.data)
    b.free()


subset('Tee', 'TeeNeck', lambda c: c.z > 1.1 and abs(c.x) < 0.128 and (c.y < 0.0 or c.z > 1.17))
O['TeeNeck'].data.materials.clear()
O['TeeNeck'].data.materials.append(bpy.data.materials['TeeTrim'])
subset('TeeTrim', 'TeeCollar', lambda c: c.z > 1.19 and abs(c.x) < 0.125)
P = co(O['HoodDown'])
w = np.zeros((len(P), len(names)))
w[:, ix['chest']] = 1
q = 0.45 * ss(0.05, 0.16, np.abs(P[:, 0]))
for sd, m in (('.L', P[:, 0] > 0), ('.R', P[:, 0] <= 0)):
    w[m, ix['shoulder' + sd]] = q[m]
    w[m, ix['chest']] -= q[m]
q = 0.85 * ss(0.045, 0.11, P[:, 1]) * ss(1.335, 1.275, P[:, 2])
w = w * (1 - q)[:, None]
w[:, ix['hood']] = q
bind(O['HoodDown'], w, 4)
for sd, sg in (('.L', 1), ('.R', -1)):
    o = O['Cuff' + sd[1]]
    w = np.zeros((len(o.data.vertices), len(names)))
    w[:, ix['twist' + sd]] = 1
    bind(o, w)
    o = O['Arm' + sd[1]]
    P = PARM
    t = armt(P)
    w = np.zeros((len(P), len(names)))
    hand = ss(AL - 0.03, AL + 0.014, t)
    fo = ss(UA - 0.038, UA + 0.038, t)
    w[:, ix['upperarm' + sd]] = (1 - hand) * (1 - fo)
    w[:, ix['forearm' + sd]] = (1 - hand) * fo
    tot = 0
    for f in FN:
        for k in (1, 2, 3):
            v = A[f'w_{f}{k}'] * (hand > 0.5)
            w[:, ix[f'{f}{k}{sd}']] = v
            tot = tot + v
    w[:, ix['hand' + sd]] = np.clip(hand - tot, 0, 1)
    w /= w.sum(1, keepdims=True)
    w = split(P * [1, 1, 1], w) if sg > 0 else splitR(P, w)
    PP = P * [sg, 1, 1]
    ks = ss(0.175, 0.12, t)[:, None]
    m = ks[:, 0] > 0
    wt = w.copy()
    wt[m] = w[m] * (1 - ks[m]) + near(PP[m], TQ, WT['Tee']) * ks[m]
    bind(o, wt)
    h = o.copy()
    h.data = o.data.copy()
    h.name = 'Hand' + sd[1]
    sc.collection.objects.link(h)
    h.modifiers.clear()
    bind(h, w)
    trim(o, t, 0.078)
    trim(h, t, AL - 0.075)
bind(O['Trousers'], legs(co(O['Trousers'])), 12)
bind(O['TrouserTrim'], near(co(O['TrouserTrim']), co(O['Trousers']), smooth(O['Trousers'], legs(co(O['Trousers'])), 12)))
bind(O['Stripe'], legs(co(O['Stripe'])), 8)
for n in ('Feet', 'ToeNails', 'ShoeL', 'ShoeR'):
    bind(O[n], foot(co(O[n])))
o = O['Head']
P = co(o)
im = [t.image for t in o.data.materials[0].node_tree.nodes if t.type == 'TEX_IMAGE'][0].copy()
im.scale(1024, 1024)
px = np.empty(1024 * 1024 * 4, 'f4')
im.pixels.foreach_get(px)
px = px.reshape(1024, 1024, 4)[..., :3]
bpy.data.images.remove(im)
li = np.empty(len(o.data.loops), int)
o.data.loops.foreach_get('vertex_index', li)
uv = np.empty(len(li) * 2)
o.data.uv_layers.active.data.foreach_get('uv', uv)
uv = uv.reshape(-1, 2)
cc = np.zeros((len(P), 3))
cc[li] = px[(uv[:, 1] * 1024).astype(int).clip(0, 1023), (uv[:, 0] * 1024).astype(int).clip(0, 1023)]
hr = is_hair(cc * 255) & ~((P[:, 2] < on_head([0, 0, CFG['hair']['above_brows']])[2]) & (np.abs(P[:, 0]) < 0.085) & (P[:, 1] < -0.06))
dc = np.linalg.norm(P - np.array(on_head(CFG['hair']['skull_centre'])), axis=1)
am = hr * 0.88 * ss(*(on_head([0, 0, h])[2] for h in CFG['hair']['loose_height']), P[:, 2]) * ss(*(d * HEAD_K for d in CFG['hair']['loose_distance']), dc)
tip = {n: np.array(B[n].tail_local) for n in JIG if n.startswith('hair')}
D = np.stack([np.exp(-((np.linalg.norm(P - t, axis=1) / 0.05) ** 2)) + 1e-06 for t in tip.values()], 1)
D /= D.sum(1, keepdims=True)
w = headw(P)
w *= (1 - am)[:, None]
for k, n in enumerate(tip):
    w[:, ix[n]] += am * D[:, k]
print('hair points', int((am > 0.05).sum()))
bind(o, w, 7)
bind(O['Chain'], headw(co(O['Chain'])))
for n in ('Cap', 'CapTrim', 'CapMetal'):
    w = np.zeros((len(O[n].data.vertices), len(names)))
    w[:, ix['cap']] = 1
    bind(O[n], w)


def solid(n, b):
    w = np.zeros((len(O[n].data.vertices), len(names)))
    w[:, ix[b]] = 1
    bind(O[n], w)


for q in 'LR':
    solid('Eye' + q, 'eye.' + q)
    solid('LidUp' + q, 'lidup.' + q)
    solid('Lash' + q, 'lidup.' + q)
    solid('LidLow' + q, 'lidlow.' + q)
for n in ('MouthBag', 'TeethUp', 'TeethLow', 'Tongue'):
    solid(n, 'head')
import moves

moves.run_(
    rig,
    dict(S=S, W=W, E=E, AX=AX, UA=UA, FA=AL - UA, HP=HP, KN=KN, AN=AN, BALL=BALL, TIP=TIP, JT=JT, JIG=JIG),
    FPS,
    sys.argv[sys.argv.index('--') + 1].split(',') if '--' in sys.argv else None,
)
for o in O:
    if o.type == 'MESH' and o.data.shape_keys:
        for kb in o.data.shape_keys.key_blocks:
            kb.value = 0
bpy.ops.wm.save_as_mainfile(filepath=work('3-rigged.blend'))
print('RIGGED', len(names), 'bones', [a.name for a in bpy.data.actions])
