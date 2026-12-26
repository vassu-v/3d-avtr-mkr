# movements: every clip is a function of u in 0..1 giving body turns, hand targets, finger shapes and foot targets
from common import CFG, on_head, work
import bpy, math, numpy as np
from mathutils import Vector, Quaternion, Matrix

pi = math.pi
s = lambda u, k=1, p=0: math.sin(2 * pi * (k * u + p))
V = lambda *a: Vector(a)


def ease(a, b, x):
    t = max(0, min(1, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


# smooth curve through (u,value) points; value number or tuple
def keys(u, *K):
    for (a, x), (b, y) in zip(K, K[1:]):
        if u <= b:
            t = ease(a, b, u)
            return tuple((p + (q - p) * t for (p, q) in zip(x, y))) if isinstance(x, tuple) else x + (y - x) * t
    return K[-1][1]


def eul(x=0, y=0, z=0):
    return (
        Quaternion((0, 0, 1), math.radians(z))
        @ Quaternion((0, 1, 0), math.radians(y))
        @ Quaternion((1, 0, 0), math.radians(x))
    )


def frame(a0, b0, a1, b1):
    def M(a, b):
        a = a.normalized()
        b = (b - a * b.dot(a)).normalized()
        return Matrix((a, b, a.cross(b))).transposed()

    return (M(a1, b1) @ M(a0, b0).transposed()).to_quaternion()


# hand shapes: curl 0..1 per finger (index, middle, ring, little, thumb), spread in degrees
SH = dict(
    rest=(0.12, 0.16, 0.2, 0.24, 0.1, 0),
    open=(-0.05, -0.05, -0.05, -0.04, -0.15, 9),
    flat=(0, 0, 0, 0, 0.05, 1),
    fist=(0.98, 1, 1, 1, 0.95, 0),
    point=(-0.03, 0.98, 1, 1, 0.9, 0),
    peace=(-0.04, -0.04, 1, 1, 0.95, 11),
    three=(-0.04, -0.04, -0.04, 1, 0.95, 7),
    four=(-0.04, -0.04, -0.04, -0.04, 0.95, 7),
    five=(-0.05, -0.05, -0.05, -0.05, -0.2, 10),
    thumb=(1, 1, 1, 1, -0.35, 0),
    loose=(0.4, 0.45, 0.5, 0.52, 0.3, 0),
    rock=(-0.04, 1, 1, -0.04, 0.9, 4),
)


def mixh(a, b, t):
    a, b = [SH[q] if isinstance(q, str) else q for q in (a, b)]
    return tuple((p + (q - p) * t for (p, q) in zip(a, b)))


class Body:
    def __init__(s, rig, G):
        s.rig = rig
        s.G = {k: Vector(v) if not isinstance(v, dict) and np.ndim(v) == 1 else v for (k, v) in G.items()}
        s.B = rig.data.bones
        ax = s.G['AX']
        q = Vector((0, 0, -1)).rotation_difference(ax)
        s.pn = q @ Vector((-1, 0, 0))
        s.err = 0

    def m(s, v, sg):
        return Vector((v[0] * sg, v[1], v[2]))

    def ik(s, A, T, la, lb, pole):
        d = T - A
        L = d.length
        L_ = min(L, (la + lb) * 0.998)
        s.err = max(s.err, L - L_)
        dn = d.normalized()
        x = (la * la - lb * lb + L_ * L_) / (2 * L_)
        h = math.sqrt(max(la * la - x * x, 0))
        p = (pole - dn * pole.dot(dn)).normalized()
        E = A + dn * x + p * h
        W = A + dn * L_
        return (E, W, -dn.cross(p))

    # a: at (wrist, in chest space at rest), pole, palm, fing, shrug
    def arm(s, out, sd, sg, a):
        G = s.G
        m = lambda v: s.m(v, sg)
        a = dict(a)
        belly = a.get('belly', 0)
        # hand rests on the belly: undo the bend of the chest so it stays put in the pocket
        if belly:
            iq = Quaternion().slerp(out['chest'].inverted(), belly)
            ch = Vector((0, -0.008, 1.03))
            w3 = ch + iq @ (m(Vector(a['at'])) - ch)
            a['at'] = tuple(m(w3))
            a['palm'] = tuple(m(iq @ m(Vector(a['palm']))))
            a['fing'] = tuple(m(iq @ m(Vector(a['fing']))))
        sh = B0 = m((0.035, 0.006, 1.222))
        lift = a.get('lift', 0)
        at = Vector(a['at'])
        S0 = m(G['S'])
        at = m(at) if a.get('mir', 1) else at
        up = max(0, (at - S0).normalized().z + 0.25) * 20 + lift
        fw = max(0, -(at - S0).normalized().y) * 6
        qs = eul(0, -sg * up, -sg * fw)
        S1 = sh + qs @ (S0 - sh)
        E, Wr, h = s.ik(S1, at, G['UA'], G['FA'], m(Vector(a.get('pole', (0.35, 1, -0.3)))))
        u0 = m(G['AX'])
        h0 = -u0.cross(Vector((0, 1, 0)) - u0 * u0.y).normalized()
        ud = (E - S1).normalized()
        fd = (Wr - E).normalized()
        qu = frame(u0, h0, ud, h)
        qf = frame(u0, h0, fd, h)
        fg = a.get('fing')
        fg = m(Vector(fg)) if fg is not None else fd
        k = a.get('k', 1 if a.get('fing') is not None else 0)
        fg = (fd * (1 - k) + fg.normalized() * k).normalized()
        pn = m(Vector(a.get('palm', (-1, 0, 0))))
        qh = frame(u0, m(s.pn), fg, pn)
        rel = qf.inverted() @ qh
        t = 2 * math.atan2(Vector((rel.x, rel.y, rel.z)).dot(u0), rel.w)
        t = (t + pi) % (2 * pi) - pi
        qf = qf @ Quaternion(u0, t * 0.12)
        qt = Quaternion(u0, t * 0.62)
        out['twist' + sd] = qt
        s.tw = max(getattr(s, 'tw', 0), abs(math.degrees(t)))
        out['shoulder' + sd] = qs
        out['upperarm' + sd] = qs.inverted() @ qu
        out['forearm' + sd] = qu.inverted() @ qf
        out['hand' + sd] = qf.inverted() @ qh

    def sole(s, rig, name='ShoeL'):
        """Points of the sole with how much the toe bone moves them, from the real shoe or bare foot."""
        s.pts = []
        for n in (name, 'Feet'):
            o = bpy.data.objects.get(n)
            if o is None:
                continue
            g = o.vertex_groups.get('toe.L')
            P = [(o.matrix_world @ v.co, v) for v in o.data.vertices]
            low = [(p, v) for p, v in P if p.z < 0.02 and p.x > 0]
            for p, v in low[:: max(1, len(low) // 220)]:
                s.pts.append((p, next((q.weight for q in v.groups if g and q.group == g.index), 0.0)))
        s.toe = rig.data.bones['toe.L'].head_local.copy()

    def under(s, T, qf, qt, an, m):
        """how far the lowest point of the sole is under the floor, for an ankle at T"""
        if not getattr(s, 'pts', None):
            return 0
        a, j = m(an), m(s.toe)
        low = 0
        for p, w in s.pts:
            p = m(p)
            z = (T + qf @ (p - a)).z
            if w:
                z += w * ((T + qf @ (j - a + qt @ (p - j))).z - z)
            low = min(low, z)
        return -low

    def fingers(s, out, sd, sg, sh):
        sh = SH[sh] if isinstance(sh, str) else sh
        J = s.G['JT']
        hq = Vector((0, 0, -1)).rotation_difference(s.G['AX'])
        for i, f in enumerate(('index', 'middle', 'ring', 'little', 'thumb')):
            c = sh[i]
            palm = hq @ (Vector((-0.5, 0.84, -0.2)).normalized() if f == 'thumb' else Vector((-1, 0, 0)))
            deg = (22, 42, 58) if f == 'thumb' else (82, 98, 62)
            for k in range(3):
                d = (Vector(J[f][k + 1]) - Vector(J[f][k])).normalized()
                a = d.cross(palm).normalized()
                q = Quaternion(a, math.radians(deg[k] * c))
                if k == 0 and f == 'thumb' and (c > 0.3):
                    q = Quaternion(hq @ Vector((0, 0, -1)), math.radians(-26 * (c - 0.3))) @ q
                if k == 0 and f != 'thumb':
                    q = (
                        Quaternion(
                            palm,
                            math.radians(
                                sh[5]
                                * {'index': 1, 'middle': -0.55 if sh[2] > 0.9 else 0.15, 'ring': -0.7, 'little': -1.6}[
                                    f
                                ]
                                * max(0, 1 - c)
                            ),
                        )
                        @ q
                    )
                out[f'{f}{k + 1}{sd}'] = Quaternion((q.w, q.x, q.y * sg, q.z * sg)) if sg < 0 else q

    def solve(s, p):
        G = s.G
        out = {b: eul(*p.get(b, (0, 0, 0))) for b in ('hips', 'spine', 'chest', 'neck', 'head')}
        hp = Vector(p.get('hip', (0, 0, 0)))
        H0 = Vector((0, -0.012, 0.76))
        qh = out['hips']
        sh = p.get('hand', {})
        for sd, sg in (('.L', 1), ('.R', -1)):
            s.arm(out, sd, sg, p['arm' + sd])
            s.fingers(out, sd, sg, sh.get(sd, 'rest'))
            f = p.get('foot' + sd, {})
            m = lambda v: s.m(v, sg)
            at = Vector(f.get('at', (0.128, 0.02, 0)))
            pitch, toe, yaw = (f.get('pitch', 0), f.get('toe', 0), f.get('yaw', -6))
            # ankle from the contact point: heel for toes-up, ball for heel-up
            qy = eul(0, 0, sg * yaw)
            qf = qy @ eul(pitch)
            an = G['AN']
            c0 = G['BALL'] if pitch > 0 else an + Vector((-0.0, 0.055, -0.088))
            piv = Vector((c0.x, c0.y, 0)) - Vector((an.x, an.y, 0))
            A0 = Vector((at.x * sg, at.y, at.z))
            pv = A0 + qy @ m(piv)
            T = pv + qf @ (m(an) - m(Vector((c0.x, c0.y, 0))))
            rl = f.get('rel', 0)
            T = T.lerp(hp + H0 + qh @ (T - Vector(f.get('from', (0, 0, 0))) - H0), rl)
            qf = qf.slerp(qh @ qf, rl)
            T.z += s.under(T, qf, eul(toe), an, m)  # the real sole never goes through the floor
            A = hp + H0 + qh @ (m(G['HP']) - H0)
            E, Wr, h = s.ik(
                A, T, (G['KN'] - G['HP']).length, (G['AN'] - G['KN']).length, m(Vector(f.get('pole', (0.16, -1, 0))))
            )
            u0 = (m(G['KN']) - m(G['HP'])).normalized()
            f0 = (m(G['AN']) - m(G['KN'])).normalized()
            h0 = -u0.cross(Vector((0, -1, 0))).normalized()
            h1 = -f0.cross(Vector((0, -1, 0))).normalized()
            qt = frame(u0, h0, E - A, h)
            qs = frame(f0, h1, Wr - E, h)
            out['thigh' + sd] = qh.inverted() @ qt
            out['shin' + sd] = qt.inverted() @ qs
            out['foot' + sd] = qs.inverted() @ qf
            out['toe' + sd] = eul(toe)
        return (out, hp)


_S = np.array(CFG['arm']['shoulder'], float)
_W = np.array(CFG['arm']['wrist'], float)
_AL = float(np.linalg.norm(_W - _S))
_HX = float(_S[0] + 0.074)
_HY = float(_S[1] - 0.026)
_HZ = float(_S[2] - math.sqrt(max((_AL * 0.992) ** 2 - (_HX - _S[0]) ** 2 - (_HY - _S[1]) ** 2, 0.01)))


def hang(x=_HX, y=_HY, z=_HZ, **k):
    return dict(at=(x, y, z), palm=(-1, 0.35, 0), pole=(0.35, 1, 0), **k)


# arm as a pendulum: a>0 back, a<0 forward with a softer elbow
def swing(a, amp=0.17, x=_HX + 0.002):
    y = _HY + amp * a * (1.0 if a < 0 else 0.85)
    return dict(
        at=(
            x - 0.012 * max(0, -a),
            y,
            float(_S[2]) - math.sqrt(max((_AL * 0.965) ** 2 - (y - float(_S[1])) ** 2, 0.01)) + 0.03 * max(0, -a) + 0.004,
        ),
        palm=(-1, 0.3, 0),
        pole=(0.35, 1, 0),
    )


def base(**k):
    p = {'arm.L': hang(), 'arm.R': hang(), 'hip': (0, 0, 0.003), 'hand': {}}
    p.update(k)
    return p


def idle(u):
    b = s(u, 2)
    w = s(u)
    return base(
        hip=(0.012 * w, 0, 0.003 - 0.0008 * b),
        hips=(0, 1.2 * w, 0),
        spine=(0.6 * b, -1.2 * w, 0),
        chest=(-1.1 * b, -0.6 * w, 1.2 * w),
        neck=(0.4 * b, 0, 0),
        head=(1 * b, 1.6 * w, 4 * s(u, 1, 0.1)),
        **{
            'arm.L': hang(_HX, _HY + 0.004 * w, _HZ + 0.002 * b),
            'arm.R': hang(_HX, _HY - 0.004 * w, _HZ + 0.002 * b),
        },
        hand={'.L': mixh('rest', 'loose', 0.25 + 0.2 * b), '.R': mixh('rest', 'loose', 0.25 - 0.2 * b)},
    )


def gait(u, step, lift, duty, bias, lean, toeoff, heel):
    def ft(v):
        v %= 1
        if v < duty:
            t = v / duty
            y = bias - step * 0.5 + step * t
            return dict(
                at=(0.108, y, 0),
                pitch=-heel * (1 - ease(0, 0.22, t)) + toeoff * ease(0.62, 1, t),
                toe=-toeoff * 0.8 * ease(0.62, 1, t),
            )
        t = (v - duty) / (1 - duty)
        e = t * t * (3 - 2 * t)
        return dict(
            at=(0.108, bias + step * 0.5 - step * e, lift * math.sin(pi * t) ** 1.2),
            pitch=toeoff * (1 - ease(0, 0.45, t)) * 1.0 - heel * ease(0.55, 1, t),
            toe=-toeoff * 0.5 * (1 - ease(0, 0.35, t)),
        )

    return (ft(u), ft(u + 0.5))


# left foot lands at u=0; pelvis is lowest at the landings, highest over the standing leg
def walk(u):
    L, Q = gait(u, 0.56, 0.07, 0.6, 0.005, 3, 36, 20)
    w = s(u, 1, 0.25)
    b = math.cos(4 * pi * u - 0.35)
    a = s(u, 1, 0.22)
    k = s(u, 1, 0.05)
    return base(
        hip=(0.02 * k, -0.004, -0.009 - 0.013 * b),
        hips=(2.0 + 0.8 * b, -3.0 * k, -8 * w),
        spine=(1.2, 2.0 * k, 5 * w),
        chest=(0.6 - 1.0 * b, 1.6 * k, 9.5 * w),
        neck=(-1.2, -0.4 * k, -3.0 * w),
        head=(-2.0 + 1.4 * math.cos(4 * pi * u - 1.2), -1.0 * k, -5.5 * w),
        **{'foot.L': L, 'foot.R': Q, 'arm.L': swing(a), 'arm.R': swing(-a)},
        hand={'.L': mixh('rest', 'loose', 0.5 - 0.3 * a), '.R': mixh('rest', 'loose', 0.5 + 0.3 * a)},
    )


def run(u):
    L, Q = gait(u, 0.66, 0.2, 0.34, 0.01, 10, 52, 8)
    w = s(u, 1, 0.25)
    b = math.cos(4 * pi * u + 1.0)
    a = s(u, 1, 0.22)
    k = s(u, 1, 0.05)
    fa = lambda a: dict(
        at=(0.205 - 0.075 * max(-a, 0), -0.115 + 0.165 * a, 0.985 - 0.075 * a + 0.02 * a * a),
        palm=(-1, 0, 0.1),
        pole=(0.3, 1, -0.25),
        fing=(-0.3, -0.9, 0.5 - 0.6 * a),
        k=0.35,
    )
    return base(
        hip=(0.008 * k, -0.02, -0.026 - 0.034 * b),
        hips=(9 + 1.5 * b, -3 * k, -11 * w),
        spine=(5, 1.5 * k, 6 * w),
        chest=(3 - 1.5 * b, 1.5 * k, 14 * w),
        neck=(-6, 0, -4.5 * w),
        head=(-9 + 1.5 * b, 0, -7 * w),
        **{'foot.L': L, 'foot.R': Q, 'arm.L': fa(a), 'arm.R': fa(-a)},
        hand={'.L': 'fist', '.R': 'fist'},
    )


def lerpa(a, b, t):
    o = dict(a)
    ks = set(a) | set(b)
    d = dict(pole=(0.5, 1, 0), palm=(-1, 0.25, 0), k=0, lift=0)
    r = {}
    f = lambda q, k: q.get(k, d.get(k))


UPW = lambda sw=0: dict(
    at=(0.335 + 0.035 * sw, -0.115, 1.3),
    palm=(0, -1, 0.12),
    fing=(0.1 + 0.42 * sw, -0.03, 1),
    pole=(0.55, 0.35, -1),
    k=1,
)


def bl(a, b, t):
    d = dict(
        at=(_HX, _HY, _HZ), pole=(0.35, 1, 0), palm=(-1, 0.35, 0), fing=(0.2, -0.05, -1), k=0, lift=0, belly=0
    )
    g = lambda q, k: q.get(k) if q.get(k) is not None else d[k]
    r = {}
    for k in d:
        x, y = (g(a, k), g(b, k))
        r[k] = tuple((p + (q - p) * t for (p, q) in zip(x, y))) if isinstance(x, tuple) else x + (y - x) * t
    m = math.sin(pi * t)
    r['at'] = (r['at'][0] + 0.03 * m, r['at'][1] - 0.1 * m, r['at'][2])
    return r


def wave(u):
    t = ease(0.02, 0.2, u) - ease(0.82, 0.99, u)
    sw = s(u * 6.0) * ease(0.17, 0.25, u) * (1 - ease(0.76, 0.84, u))
    b = s(u, 2)
    return base(
        hip=(-0.012 * t, 0, 0.003),
        hips=(0, -1.5 * t, 0),
        spine=(0, 2 * t, 0),
        chest=(0, 2 * t, 4 * t),
        head=(-2 * t, -5 * t, 3 * t + 1.5 * sw),
        **{'arm.R': bl(hang(), UPW(sw), t), 'arm.L': hang(_HX, _HY, _HZ + 0.0015 * b)},
        hand={'.R': mixh('rest', 'open', t), '.L': 'rest'},
    )


def frontal(x=0.17, y=-0.255, z=1.13):
    return dict(at=(x, y, z), palm=(0, 1, -0.05), fing=(-0.1, -0.05, 1), pole=(0.55, 0.55, -1), k=1)


# sequence of hand shapes
def shapes(seq, u, t0, t1):
    n = len(seq)
    x = (u - t0) / (t1 - t0) * n
    i = max(0, min(n - 1, int(x)))
    a = seq[i - 1] if i else seq[0]
    return mixh(a, seq[i], ease(0, 0.32, x - i))


def thumbs(u):
    t = ease(0.05, 0.26, u) - ease(0.8, 0.98, u)
    pop = math.sin(pi * max(0, min(1, (u - 0.22) / 0.12)))
    A = dict(
        at=(0.15, -0.29 + 0.0, 1.085 + 0.012 * pop), palm=(-1, 0.12, 0), fing=(-0.25, -1, 0.1), pole=(0.6, 0.5, -1), k=1
    )
    return base(
        hip=(0, 0, 0.003),
        chest=(0, 0, 6 * t),
        head=(3 * t - 4 * pop, -5 * t, 0),
        spine=(1.5 * t, 0, 0),
        **{'arm.R': bl(hang(), A, t)},
        hand={'.R': mixh('rest', 'thumb', ease(0.1, 0.24, u) - ease(0.82, 0.95, u)), '.L': 'rest'},
    )


def peace(u):
    t = ease(0.05, 0.25, u) - ease(0.8, 0.98, u)
    w = s(u * 3) * t
    A = dict(at=(0.235, -0.215, 1.24), palm=(0, -1, 0), fing=(0.18 + 0.1 * w, -0.05, 1), pole=(0.6, 0.4, -1), k=1)
    return base(
        hip=(0.01 * t, 0, 0.003),
        hips=(0, 2 * t, 0),
        chest=(0, -2 * t, -5 * t),
        head=(0, 7 * t + 1.5 * w, 0),
        **{'arm.R': bl(hang(), A, t)},
        hand={'.R': mixh('rest', 'peace', ease(0.08, 0.24, u) - ease(0.82, 0.95, u)), '.L': 'rest'},
    )


def count(u):
    t = ease(0.03, 0.14, u) - ease(0.88, 0.99, u)
    A = dict(at=(0.215, -0.235, 1.2), palm=(0, -1, 0), fing=(0.08, -0.03, 1), pole=(0.6, 0.4, -1), k=1)
    seq = ['fist', 'point', 'peace', 'three', 'four', 'five', 'fist']
    x = (u - 0.12) / 0.76 * 7
    bump = 0.01 * math.sin(pi * (x % 1) / 0.35) if 0 < x < 7 and x % 1 < 0.35 else 0
    h = shapes(seq, u, 0.12, 0.88) if u > 0.12 else mixh('rest', 'fist', ease(0.03, 0.12, u))
    h = mixh(h, 'rest', ease(0.9, 0.99, u))
    A['at'] = (A['at'][0], A['at'][1], A['at'][2] + bump)
    return base(
        hip=(0, 0, 0.003),
        chest=(0, 0, 3 * t),
        head=(2 * t - 60 * bump, -3 * t, -6 * t),
        **{'arm.R': bl(hang(), A, t)},
        hand={'.R': h, '.L': 'rest'},
    )


def jump(u):
    z = keys(
        u, (0, 0.003), (0.24, -0.15), (0.36, 0.02), (0.5, 0.24), (0.64, 0.0), (0.74, -0.12), (0.92, 0.003), (1, 0.003)
    )
    air = max(0, z - 0.0)
    c = max(0, 0.003 - z) / 0.153
    up = ease(0.24, 0.42, u) - ease(0.6, 0.8, u)
    lf = max(0, z - 0.012)
    f = dict(
        at=(0.128, 0.02, lf * 1.0),
        pitch=38 * (ease(0.28, 0.38, u) - ease(0.6, 0.68, u)),
        toe=-26 * (ease(0.28, 0.34, u) - ease(0.36, 0.44, u)),
    )
    tuck = 0.05 * (ease(0.4, 0.5, u) - ease(0.54, 0.64, u))
    f['at'] = (0.128, 0.02 + tuck, lf + tuck)
    back = ease(0.06, 0.22, u) - ease(0.24, 0.36, u)
    A = bl(
        bl(hang(), dict(at=(0.26, 0.19, 0.9), palm=(-1, 0, 0)), back),
        dict(at=(0.33, -0.055, 1.5), palm=(-0.5, -1, 0), fing=(0.35, 0, 1), pole=(0.8, 0.5, -0.2), k=0.8),
        up,
    )
    return base(
        hip=(0, 0.045 * c, z),
        hips=(22 * c, 0, 0),
        spine=(12 * c - 5 * up, 0, 0),
        chest=(6 * c - 5 * up, 0, 0),
        neck=(-12 * c, 0, 0),
        head=(-18 * c - 4 * up, 0, 0),
        **{'foot.L': f, 'foot.R': dict(f), 'arm.L': A, 'arm.R': dict(A)},
        hand={k: mixh(mixh('rest', 'fist', max(back, 0)), 'open', up) for k in ('.L', '.R')},
    )


# two-step with rolling fists, then points
def dance(u):
    b = abs(s(u, 4))
    w = s(u, 2)
    r = 2 * pi * u * 8
    side = ease(0, 0.08, u) - ease(0.42, 0.5, u)
    pt = ease(0.5, 0.58, u) - ease(0.92, 1, u)
    sg = 1 if s(u, 2) > 0 else -1
    q = abs(w)
    fl = dict(at=(0.15, 0.02, 0.045 * max(0, -w) ** 2), pitch=16 * max(0, -w))
    fr = dict(at=(0.15, 0.02, 0.045 * max(0, w) ** 2), pitch=16 * max(0, w))
    g = lambda ph: dict(
        at=(0.125, -0.225 + 0.05 * math.cos(r + ph), 1.06 + 0.05 * math.sin(r + ph)),
        palm=(0, 1, 0),
        fing=(-1, -0.25, 0),
        pole=(1, 0.3, -0.35),
        k=0.8,
    )
    Pt = lambda k: dict(
        at=(0.335, -0.1, 1.36) if k else (0.24, 0.02, 0.93),
        palm=(-0.2, -1, -0.2) if k else (-0.6, 0, -1),
        fing=(0.6, -0.15, 1) if k else (0.8, -0.4, -0.4),
        pole=(0.6, 0.6, -1),
        k=0.9,
    )
    kl = ease(-0.6, 0.6, w)
    L = bl(Pt(0), Pt(1), kl)
    Q = bl(Pt(0), Pt(1), 1 - kl)
    N = hang()
    L = bl(bl(N, g(0), side), L, pt)
    Q = bl(bl(N, g(pi), side), Q, pt)
    return base(
        hip=(0.045 * w, 0, -0.045 + 0.026 * b),
        hips=(3, 4 * w, 6 * w),
        spine=(3, -3 * w, -3 * w),
        chest=(1, -4 * w, -7 * w),
        neck=(0, 2 * w, 0),
        head=(3 - 5 * b, 4 * w, 3 * w),
        **{'foot.L': fl, 'foot.R': fr, 'arm.L': L, 'arm.R': Q},
        hand={'.L': mixh(mixh('rest', 'fist', side), 'point', pt), '.R': mixh(mixh('rest', 'fist', side), 'point', pt)},
    )


def talk(u):
    a = 0.5 + 0.5 * s(u, 2)
    b = 0.5 + 0.5 * s(u, 3, 0.2)
    e = ease(0, 0.1, u) - ease(0.9, 1, u)
    L = dict(at=(0.2, -0.225, 1.0 + 0.05 * a), palm=(-0.35, -0.15, 1), fing=(0.15, -1, 0.25), pole=(0.7, 0.5, -1), k=1)
    Q = dict(at=(0.2, -0.225, 1.0 + 0.055 * b), palm=(-0.35, -0.15, 1), fing=(0.15, -1, 0.25), pole=(0.7, 0.5, -1), k=1)
    return base(
        hip=(0.008 * s(u), 0, 0.003),
        spine=(1, 0, 2 * s(u)),
        chest=(0, 0, 3 * s(u)),
        head=(2 * s(u, 3), 3 * s(u, 1, 0.3), 5 * s(u, 1)),
        **{'arm.L': bl(hang(), L, e * (0.55 + 0.45 * a)), 'arm.R': bl(hang(), Q, e)},
        hand={'.L': mixh('rest', 'flat', e), '.R': mixh('rest', 'open', e * 0.8)},
    )


def clap(u):
    e = ease(0.02, 0.14, u) - ease(0.86, 0.98, u)
    n = 6
    ph = max(0, min(n, (u - 0.14) / 0.72 * n))
    g = abs(math.sin(pi * ph)) if 0 < ph < n else 1
    o = 0.02 + 0.075 * g**0.8
    A = dict(
        at=(o, -0.262 - 0.01 * g, 1.075 + 0.012 * g),
        palm=(-1, -0.12 * g, 0),
        fing=(-0.1, -0.75, 0.75),
        pole=(0.9, 0.45, -0.75),
        k=1,
    )
    bo = (1 - g) * e
    return base(
        hip=(0, 0, 0.002 - 0.006 * bo),
        spine=(1.5 * e, 0, 0),
        chest=(1.5 * bo, 0, 2 * s(u * 2) * e),
        head=(3 * bo - 3 * e, 2.5 * s(u * 2) * e, 0),
        **{'arm.L': bl(hang(), A, e), 'arm.R': bl(hang(), dict(A, at=(o, -0.262 - 0.01 * g, 1.07 + 0.012 * g)), e)},
        hand={k: mixh('rest', 'flat', e) for k in ('.L', '.R')},
    )


def shrug(u):
    e = ease(0.1, 0.3, u) - ease(0.66, 0.88, u)
    A = dict(at=(0.3, -0.175, 1.03), palm=(-0.1, -0.3, 1), fing=(0.75, -0.7, 0.1), pole=(0.35, 1, -0.9), k=1, lift=15)
    return base(
        hip=(0, 0, 0.003 - 0.004 * e),
        spine=(-1.5 * e, 0, 0),
        chest=(1.5 * e, 0, 0),
        neck=(3 * e, 0, 0),
        head=(-3 * e, 9 * e, 2 * e),
        **{'arm.L': bl(hang(), A, e), 'arm.R': bl(hang(), dict(A), e)},
        hand={k: mixh('rest', 'open', e * 0.75) for k in ('.L', '.R')},
    )


def laugh(u):
    e = ease(0.02, 0.16, u) - ease(0.84, 0.98, u)
    h = abs(s(u, 5.5)) * e
    big = ease(0.35, 0.5, u) - ease(0.62, 0.8, u)
    A = dict(at=(0.115, -0.205, 1.01), palm=(-0.15, 1, 0.1), fing=(-1, -0.05, 0.05), pole=(1, 0.2, -0.35), k=1)
    return base(
        hip=(0, 0.01 * e, 0.002 - 0.012 * e - 0.008 * h),
        hips=(5 * e, 0, 0),
        spine=(7 * e + 3 * h - 9 * big, 0, 0),
        chest=(4 * e + 3.5 * h - 7 * big, 0, 0),
        neck=(-3 * e, 0, 0),
        head=(-6 * e + 4 * h - 11 * big, 3 * s(u, 1.5) * e, 0),
        **{'arm.R': bl(hang(), A, e), 'arm.L': bl(hang(), hang(_HX + 0.011, _HY - 0.038 + 0.02 * h, _HZ + 0.0185), e)},
        hand={'.R': mixh('rest', 'flat', e), '.L': mixh('rest', 'loose', e)},
    )


def think(u):
    e = ease(0.04, 0.22, u) - ease(0.82, 0.97, u)
    n = s(u, 2) * e
    tap = max(0, s(u, 8)) * (ease(0.45, 0.5, u) - ease(0.68, 0.72, u))
    R_ = dict(at=(0.05, -0.212, 1.218), palm=(-0.55, 0.85, 0.05), fing=(-0.3, 0.1, 1), pole=(0.55, -0.1, -1), k=1)
    L_ = dict(at=(-0.045, -0.245, 1.01), palm=(0, 0.6, 0.8), fing=(-1, -0.1, 0.18), pole=(1, 0.3, -0.5), k=1)
    return base(
        hip=(-0.012 * e, 0, 0.0025),
        hips=(0, 2 * e, 0),
        spine=(1 * e, -2 * e, 0),
        chest=(1.5 * e, -1 * e, -4 * e),
        neck=(2 * e, 0, 0),
        head=(-4 * e + 1.5 * n, 6 * e, -7 * e + 2 * n),
        **{'arm.R': bl(hang(), R_, e), 'arm.L': bl(hang(), L_, e)},
        hand={'.R': mixh('rest', (0.05 + 0.25 * tap, 0.92, 0.98, 1.0, 0.1, 0), e), '.L': mixh('rest', 'loose', e)},
    )


# backflip: swing, launch, tuck, open, land
def flip(u):
    z = keys(
        u,
        (0, 0.003),
        (0.1, 0.003),
        (0.27, -0.17),
        (0.36, 0.02),
        (0.53, 0.56),
        (0.7, 0.04),
        (0.78, -0.15),
        (0.93, 0.003),
        (1, 0.003),
    )
    c = max(0, min(1, (0.003 - z) / 0.17))
    tk = ease(0.38, 0.48, u) - ease(0.58, 0.67, u)
    rot = -360 * (lambda t: t * t * (3 - 2 * t))(max(0, min(1, (u - 0.355) / (0.695 - 0.355))))
    air = ease(0.345, 0.375, u) - ease(0.68, 0.705, u)
    lf = max(0, z - 0.02)
    f = dict(
        at=(0.128, 0.02 - 0.13 * tk, lf + 0.235 * tk),
        pitch=34 * (ease(0.3, 0.37, u) - ease(0.6, 0.69, u)),
        toe=-22 * (ease(0.3, 0.34, u) - ease(0.37, 0.42, u)),
        rel=air,
        pole=(0.25, -1, 0),
    )
    f['from'] = (0, 0, z)
    back = ease(0.1, 0.24, u) - ease(0.27, 0.36, u)
    up = ease(0.27, 0.37, u) - ease(0.4, 0.47, u)
    hug = ease(0.4, 0.48, u) - ease(0.57, 0.65, u)
    ld = ease(0.64, 0.72, u) - ease(0.8, 0.95, u)
    A = bl(hang(), dict(at=(0.26, 0.2, 0.92), palm=(-1, 0, 0)), back)
    A = bl(A, dict(at=(0.24, -0.1, 1.555), palm=(-0.6, -0.8, 0), fing=(0, 0, 1), pole=(0.9, 0.4, -0.2), k=0.8), up)
    A = bl(A, dict(at=(0.19, -0.3, 0.96), palm=(-0.8, 0.5, 0), fing=(-0.3, -0.3, -1), pole=(1, 0.3, 0.1), k=0.7), hug)
    A = bl(A, dict(at=(0.33, -0.26, 1.1), palm=(0, 0, -1), fing=(0.3, -1, 0.1), pole=(0.8, 0.5, -0.6), k=0.8), ld)
    return base(
        hip=(0, 0.045 * c + 0.05 * (ease(0.36, 0.55, u) - ease(0.75, 0.95, u)), z),
        hips=(24 * c + rot, 0, 0),
        spine=(14 * c + 14 * tk, 0, 0),
        chest=(7 * c + 12 * tk, 0, 0),
        neck=(-10 * c - 8 * up, 0, 0),
        head=(-18 * c - 14 * up + 10 * tk, 0, 0),
        **{'foot.L': f, 'foot.R': dict(f), 'arm.L': A, 'arm.R': dict(A)},
        hand={k: mixh('rest', 'fist', max(back, hug, up * 0.6)) for k in ('.L', '.R')},
    )


_pk = np.load(work('pocket.npz'))


# hand flat on the belly inside the pocket; out slides it back along its own line
def pocket(out=0.0, up=0.0):
    e0, e1, n = (np.array(_pk[k]) for k in ('e0', 'e1', 'n'))
    d = (e1 - e0) / np.linalg.norm(e1 - e0)
    n = n - d * (n @ d)
    n /= np.linalg.norm(n)
    w = e0 - d * (0.04 + out) + n * (0.0065 + 0.024 * min(1, out / 0.1)) + np.array([0, 0, up])
    return dict(at=tuple(w), palm=tuple(-n), fing=tuple(d), pole=(0.95, 0.55, -0.25), k=1, belly=1.0)


PKH = (0.34, 0.38, 0.42, 0.46, 0.3, 0)


def pockets(u):
    b = s(u, 2)
    w = s(u)
    return base(
        hip=(0.016 + 0.006 * w, 0, 0.0015 - 0.0008 * b),
        hips=(0, 2.0 + 0.8 * w, 0),
        spine=(-1.5 + 0.6 * b, -2.2 - 0.8 * w, 0),
        chest=(-0.8 * b, -0.6, 1.0 * w),
        neck=(1, 0, 0),
        head=(-1 + 1.0 * b, 2.0 + 2 * w, 7 * s(u, 1, 0.1)),
        **{
            'arm.L': pocket(0, 0.002 * b),
            'arm.R': pocket(0, 0.002 * b),
            'foot.L': dict(at=(0.15, -0.012, 0), yaw=2),
            'foot.R': dict(at=(0.112, 0.028, 0), yaw=-8),
        },
        hand={'.L': PKH, '.R': PKH},
    )


def pocketsin(u):
    p = pockets(0)
    q = base()
    t = ease(0, 0.95, u)
    o = {}
    for k in ('hip', 'hips', 'spine', 'chest', 'neck', 'head'):
        a, b = (q.get(k, (0, 0, 0)), p.get(k, (0, 0, 0)))
        o[k] = tuple((x + (y - x) * t for (x, y) in zip(a, b)))
    A = bl(hang(), pocket(0.135), ease(0, 0.5, u))
    A = bl2(A, pocket(0), ease(0.48, 0.95, u))
    o.update(
        {
            'arm.L': A,
            'arm.R': dict(A),
            'foot.L': dict(
                at=(0.128 + 0.022 * t, 0.02 - 0.032 * t, 0.022 * math.sin(pi * ease(0.1, 0.6, u))), yaw=-6 + 8 * t
            ),
            'foot.R': dict(at=(0.128 - 0.016 * t, 0.02 + 0.008 * t, 0), yaw=-6 - 2 * t),
            'hand': {k: mixh(mixh('rest', 'flat', ease(0.1, 0.45, u)), PKH, ease(0.55, 0.95, u)) for k in ('.L', '.R')},
        }
    )
    return o


def bl2(a, b, t):
    return {
        k: (
            tuple((p + (q - p) * t for (p, q) in zip(a[k], b[k])))
            if isinstance(b.get(k), tuple)
            else a.get(k, 0) + (b[k] - a.get(k, 0)) * t
        )
        for k in b
    }


# easy walk, hands in the pockets
def stroll(u):
    L, Q = gait(u, 0.43, 0.055, 0.62, 0.01, 1, 30, 16)
    w = s(u, 1, 0.25)
    b = math.cos(4 * pi * u - 0.35)
    k = s(u, 1, 0.05)
    return base(
        hip=(0.024 * k, 0.004, -0.006 - 0.009 * b),
        hips=(0, -3.2 * k, -3.0 * w),
        spine=(-2, 2.4 * k, 1.5 * w),
        chest=(-0.5 * b, 2.2 * k, 2.0 * w),
        neck=(0, -0.6 * k, -0.8 * w),
        head=(-1 + 1.6 * math.cos(4 * pi * u - 1.2), 1.5 * k, -0.5 * w),
        **{'foot.L': L, 'foot.R': Q, 'arm.L': pocket(0, 0.003 * b), 'arm.R': pocket(0, 0.003 * b)},
        hand={'.L': PKH, '.R': PKH},
    )


PINCH = (0.22, 0.24, 0.28, 0.34, 0.62, 0)


# hand to the brim, lift, tuck the cap away behind the hip, shake the hair loose
def capoff(u, sh=1.0):
    G = dict(at=tuple(on_head((0.15, -0.235, 1.478))), palm=(0, 0.1, -1), fing=(-0.52, 0.85, 0.06), pole=(1, 0.1, -0.35), k=1, lift=6)
    U = dict(at=tuple(on_head((0.16, -0.262, 1.592))), palm=(0, 0.1, -1), fing=(-0.52, 0.85, 0.06), pole=(1, 0.1, -0.2), k=1, lift=20)
    SD = dict(
        at=(0.4, -0.15, 1.44), palm=(-0.35, 0.15, -0.95), fing=(-0.35, 0.55, 0.55), pole=(1, 0.2, -0.5), k=1, lift=12
    )
    M = dict(
        at=(0.4, -0.12, 1.19), palm=(-0.45, 0.2, -0.9), fing=(0.15, -0.75, -0.65), pole=(1, 0.5, -0.4), k=1, lift=4
    )
    K = dict(at=(0.2, 0.15, 0.93), palm=(-0.2, 1, -0.1), fing=(-0.45, 0.1, -1), pole=(0.9, 0.9, 0.2), k=0.8, lift=0)
    A = bl(hang(), G, ease(0.04, 0.22, u))
    A = bl2(A, U, ease(0.29, 0.44, u))
    A = bl2(A, SD, ease(0.43, 0.55, u))
    A = bl2(A, M, ease(0.53, 0.65, u))
    A = bl2(A, K, ease(0.62, 0.75, u))
    A = bl2(A, dict(bl(hang(), hang(), 0)), ease(0.79, 0.97, u))
    nod = ease(0.1, 0.26, u) - ease(0.42, 0.58, u) + 0.8 * (ease(0.29, 0.42, u) - ease(0.44, 0.56, u))
    e = (ease(0.55, 0.62, u) - ease(0.8, 0.92, u)) * sh
    tw = ease(0.55, 0.7, u) - ease(0.8, 0.96, u)
    return base(
        hip=(0, 0, 0.0025),
        spine=(0, 0, 0),
        chest=(1.5 * nod, 0, -6 * tw),
        neck=(2 * nod, 0, 0),
        head=(7 * nod - 3 * e, 3 * nod + 4 * s((u - 0.55) * 7.5) * e, 15 * s((u - 0.55) * 7.5) * e + 4 * tw),
        **{'arm.R': A},
        hand={'.R': mixh('rest', PINCH, ease(0.1, 0.24, u) - ease(0.8, 0.94, u)), '.L': 'rest'},
    )


def capon(u):
    return capoff(1 - u, 0.0)


CL = [
    ('CapOff', 84, capoff),
    ('CapOn', 72, capon),
    ('Idle', 150, idle),
    ('Walk', 32, walk),
    ('Run', 20, run),
    ('Wave', 90, wave),
    ('ThumbsUp', 84, thumbs),
    ('Peace', 90, peace),
    ('Count', 210, count),
    ('Clap', 84, clap),
    ('Shrug', 72, shrug),
    ('Think', 130, think),
    ('Laugh', 96, laugh),
    ('Jump', 54, jump),
    ('Backflip', 66, flip),
    ('Dance', 128, dance),
    ('Talk', 120, talk),
    ('Pockets', 150, pockets),
    ('PocketsIn', 36, pocketsin),
    ('Stroll', 38, stroll),
]
LOOPS = ('Idle', 'Walk', 'Run', 'Dance', 'Talk', 'Pockets', 'Stroll')


# spring that chases the keyed curve: drag, small overshoot, settle
def follow(X, hz, z, loop, sub=5, FPS=30):
    X = np.asarray(X, float)
    n = len(X) - 1
    w = 2 * pi * hz
    x = X[0].copy()
    v = 0 * x
    dt = 1 / FPS / sub
    out = [x.copy()]
    laps = 3 if loop else 1
    for i in range(n * laps):
        a, b = (X[i % n], X[i % n + 1])
        for j in range(sub):
            y = a + (b - a) * (j + 1) / sub
            v = v + (w * w * (y - x) - 2 * z * w * v) * dt
            x = x + v * dt
        out.append(x.copy())
    o = np.array(out[-(n + 1) :]) if loop else np.array(out)
    if loop:
        o[-1] = o[0]
    else:
        k = np.clip((np.arange(n + 1) - (n - 10)) / 10, 0, 1)[:, None]
        o = o * (1 - k) + X * k
    return o


# drawstrings: a light two-link pendulum on the moving chest; Q chest turns, H chest places; never into the chest
def strings(Q, H, loop, FPS=30):
    n = len(Q)
    P = np.array([list(H[i] + Q[i] @ Vector((0, -0.12, 0.16))) for i in range(n)])
    acc = np.zeros_like(P)
    for i in range(n):
        a, b, c = (
            (P[(i - 1) % (n - 1)], P[i % (n - 1)], P[(i + 1) % (n - 1)])
            if loop
            else (P[max(i - 1, 0)], P[i], P[min(i + 1, n - 1)])
        )
        acc[i] = (a + c - 2 * b) * FPS * FPS
    acc = np.clip(acc, -14, 14)
    st = np.zeros((2, 2))
    ve = np.zeros((2, 2))
    R = []
    laps = n - 1 if loop else n  # the last picture of a loop is the first one again
    for i in range(laps * (3 if loop else 1)):
        k = i % laps
        g = Q[k].inverted() @ Vector((-acc[k][0], -acc[k][1], -9.8 - acc[k][2]))
        g = g if g.length > 2 else Vector((0, 0, -2))
        t = np.array([math.degrees(math.atan2(-g.y, max(-g.z, 3))), math.degrees(math.atan2(g.x, max(-g.z, 3)))])
        t = np.array([max(0, min(46, t[0])), max(-32, min(32, t[1]))])
        for j, (hz, z) in enumerate(((2.1, 0.3), (2.9, 0.24))):
            tg = t if j == 0 else t + 0.35 * (t - st[0])
            for _ in range(6):
                ve[j] += ((2 * pi * hz) ** 2 * (tg - st[j]) - 2 * z * 2 * pi * hz * ve[j]) / FPS / 6
                st[j] += ve[j] / FPS / 6
            if st[j][0] < 0:
                st[j][0] = 0
                ve[j][0] *= -0.25
        R.append(st.copy())
    return np.array(R[-laps:] + [R[-laps]] if loop else R[-n:])


# Between two directions a hand or a foot can flip over within one picture. Such a turn is spread over its neighbours.
def unsnap(r, loop, most=22):
    n = len(r)
    ang = lambda a, b: math.degrees(2 * math.acos(min(1, abs(a.dot(b)))))
    for _ in range(6):
        st = [ang(r[i], r[i + 1]) for i in range(n - 1)]
        k = max(range(n - 1), key=lambda i: st[i])
        if st[k] <= most:
            break
        a, b = k, k + 1
        while (ang(r[a], r[b]) * 1.5 / (b - a) > most * 0.8 or b - a < 5) and (a > 0 or b < n - 1):
            a, b = max(0, a - 1), min(n - 1, b + 1)
        p, q = r[a].copy(), r[b].copy()
        for i in range(a + 1, b):
            t = (i - a) / (b - a)
            r[i] = p.slerp(q, t * t * (3 - 2 * t))
    return r


# the same springs as in the viewer, baked into the clip
def jiggle(rig, G, FPS, n, PS, loop, rows, locs):
    B = rig.data.bones
    J = G['JIG']
    N = len(locs)
    rest = {b.name: b.matrix_local.copy() for b in B}
    par = {b.name: b.parent.name if b.parent else None for b in B}
    need = [b.name for b in B if b.name in ('root', 'hips', 'spine', 'chest', 'neck', 'head')]
    W = []
    for i in range(N):
        w = {}
        for b in need:
            l = Matrix.Translation(locs[i] if b == 'hips' else (0, 0, 0)) @ rows[b][i].to_matrix().to_4x4()
            w[b] = (w[par[b]] @ rest[par[b]].inverted() @ rest[b] if par[b] else rest[b]) @ l
        W.append(w)
    for b, j in J.items():
        p = j['p']
        R = rest[p].inverted() @ rest[b]
        tip = R @ Vector((0, B[b].length, 0))
        d0 = (R.to_quaternion() @ Vector((0, 1, 0))).normalized()
        iq = rest[p].to_quaternion().inverted()
        g0 = iq @ Vector((0, 0, -1))
        ou = iq @ Vector(j['out']).normalized() if j['out'] else None
        T = [W[i][p] @ tip for i in range(N)]
        x = Vector((0, 0, 0))
        v = Vector((0, 0, 0))
        wz = 2 * pi * j['hz']
        out = []
        M = N - 1
        for i in range(N * (3 if loop else 1)):
            k = i % N if not loop else i % M
            a, c, e = (T[(k - 1) % M], T[k], T[(k + 1) % M]) if loop else (T[max(k - 1, 0)], T[k], T[min(k + 1, N - 1)])
            ac = (a + e - 2 * c) * FPS * FPS / 9.8
            ac = ac if ac.length < 3 else ac.normalized() * 3
            q = W[k][p].to_quaternion().inverted()
            f = (q @ Vector((0, 0, -1)) - g0) * 0.55 - q @ ac
            f = f - d0 * f.dot(d0)
            t = f * j['gain'] * 0.62
            t = t.normalized() * j['lim'] * math.tanh(t.length / j['lim']) if t.length > 1e-06 else t
            for _ in range(6):
                v += (wz * wz * (t - x) - 2 * j['z'] * wz * v) / FPS / 6
                x += v / FPS / 6
            if ou is not None and x.dot(ou) < -0.015:
                x -= ou * (x.dot(ou) + 0.015)
                v *= 0.6
            if x.length > j['lim'] * 1.3:
                x = x.normalized() * j['lim'] * 1.3
            out.append(x.copy())
        out = out[-N:] if not loop else out[2 * M : 3 * M] + [out[2 * M]]
        r = R.to_quaternion()
        rows[b] = [r.inverted() @ d0.rotation_difference((d0 + x_).normalized()) @ r for x_ in out]
    return W


# the cap stays in the hand between grabbing and hiding
def capkeys(rig, n, L, rows, locs, W):
    B = rig.data.bones
    rest = {b.name: b.matrix_local.copy() for b in B}
    ch = ['shoulder.R', 'upperarm.R', 'forearm.R', 'hand.R']
    Dh = []
    Dd = []
    for i in range(L + 1):
        m = W[i]['chest']
        p = 'chest'
        for b in ch:
            m = m @ rest[p].inverted() @ rest[b] @ rows[b][i].to_matrix().to_4x4()
            p = b
        Dh.append(m @ rest['hand.R'].inverted())
        Dd.append(W[i]['head'] @ rest['head'].inverted())
    off = n == 'CapOff'
    g = round((0.27 if off else 0.73) * L)
    gr = Dh[g].inverted() @ Dd[g]
    loc = []
    rot = []
    sca = []
    for i in range(L + 1):
        held = i > g if off else i < g
        D = Dh[i] @ gr if held else Dd[i]
        m = rest['cap'].inverted() @ Dd[i].inverted() @ D @ rest['cap']
        a, b, _ = m.decompose()
        u = i / L if off else 1 - i / L
        loc.append(a)
        rot.append(b)
        sca.append(max(0.001, 1 - ease(0.745, 0.785, u)))
    return (loc, rot, sca)


def run_(rig, G, FPS, only):
    bd = Body(rig, G)
    bd.sole(rig)
    rig.animation_data_create()
    rq = {b.name: b.matrix_local.to_quaternion() for b in rig.data.bones}
    hb = rig.data.bones['hips']
    for b in rig.pose.bones:
        b.rotation_mode = 'QUATERNION'
    for n, L, f in CL:
        if only and n not in only:
            continue
        loop = n in LOOPS
        PS = [f(i / L if i < L else 0.0 if loop else 1.0) for i in range(L + 1)]
        bd.err = 0
        bd.tw = 0
        ac = bpy.data.actions.new(n)
        ac.use_fake_user = True
        rig.animation_data.action = ac
        rows = {b: [] for b in rq}
        loc = []
        if n not in ('Walk', 'Run', 'Stroll', 'Pockets', 'PocketsIn'):
            for b, hz in (('spine', 4.2), ('chest', 3.4), ('neck', 2.8), ('head', 2.4)):
                for p_, v_ in zip(PS, follow([p_.get(b, (0, 0, 0)) for p_ in PS], hz, 0.55, loop)):
                    p_[b] = tuple(v_)
        SO = [bd.solve(p_) for p_ in PS]
        cq = [o['hips'] @ o['spine'] @ o['chest'] for (o, _) in SO]
        sp = Vector((0, -0.012, 0.88))
        ch = Vector((0, -0.008, 1.03))
        h0 = Vector((0, -0.012, 0.76))
        cp = [hp + h0 + o['hips'] @ (sp - h0 + o['spine'] @ (ch - sp)) for (o, hp) in SO]
        ST = strings(cq, cp, loop)
        for i in range(L + 1):
            o, hp = SO[i]
            (a1, r1), (a2, r2) = ST[i]
            a2 = max(a2, a1 * 0.8)
            for sd in ('.L', '.R'):
                o['string1' + sd] = eul(-a1, -r1, 0)
                o['string2' + sd] = eul(-(a2 - a1), -(r2 - r1), 0)
            loc.append(rq['hips'].inverted() @ hp)
            for b in rq:
                q = o.get(b, Quaternion())
                q = rq[b].inverted() @ q @ rq[b]
                if rows[b] and rows[b][-1].dot(q) < 0:
                    q.negate()
                rows[b].append(q)
        for b in rows:
            # legs only in the backflip, where the flip happens in the air; on the ground this would move the feet
            if b.split('.')[0] in ('forearm', 'twist', 'hand', 'foot'):
                unsnap(rows[b], loop)
            elif n == 'Backflip' and b.split('.')[0] in ('thigh', 'shin'):
                unsnap(rows[b], loop, 45)  # a short spread, so it is over before the landing
        W_ = jiggle(rig, G, FPS, n, PS, loop, rows, loc)
        cap = capkeys(rig, n, L, rows, loc, W_) if n in ('CapOn', 'CapOff') else None
        if cap:
            rows['cap'] = cap[1]

        def fc(path, j, vals, grp):
            c = (
                ac.fcurve_ensure_for_datablock(rig, path, index=j)
                if hasattr(ac, 'fcurve_ensure_for_datablock')
                else ac.fcurves.new(path, index=j)
            )
            c.keyframe_points.add(len(vals))
            c.keyframe_points.foreach_set('co', np.c_[np.arange(len(vals)), vals].astype('f4').ravel())
            c.update()

        for b, r in rows.items():
            a = np.array(r)
            if b != 'root':
                [fc(f'pose.bones["{b}"].rotation_quaternion', j, a[:, j], b) for j in range(4)]
        for j in range(3):
            fc('pose.bones["hips"].location', j, np.array(loc)[:, j], 'hips')
        if cap:
            for j in range(3):
                fc('pose.bones["cap"].location', j, np.array(cap[0])[:, j], 'cap')
                fc('pose.bones["cap"].scale', j, np.array(cap[2]), 'cap')
        print('CLIP', n, L, 'reach missed by', round(bd.err * 1000, 1), 'mm, wrist turn', round(bd.tw))
    rig.animation_data.action = bpy.data.actions[only[0] if only else 'Idle']
