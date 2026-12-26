# silver curb chain along a closed loop of points: make_chain(name, pts(Nx3 closed), link_len, wire) -> object
import bpy, math, numpy as np


def make_chain(name, pts, link=0.0105, wire=0.0014, ref=(0, 0, 0.6)):
    P = np.vstack([pts, pts[:1]])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    pitch = link * 0.62
    n = int(round(s[-1] / pitch / 2)) * 2
    pitch = s[-1] / n
    at = lambda t: np.stack([np.interp(t % s[-1], s, P[:, k]) for k in range(3)], -1)
    A, B = (26, 9)
    a = np.linspace(0, 2 * math.pi, A, endpoint=False)
    b = np.linspace(0, 2 * math.pi, B, endpoint=False)
    V = []
    F = []
    w = link * 0.34
    L = link * 0.5
    for i in range(n):
        c = at(np.array([i * pitch]))[0]
        t = at(np.array([i * pitch + pitch]))[0] - at(np.array([i * pitch - pitch]))[0]
        t /= np.linalg.norm(t)
        o = c - np.array(ref)
        o -= t * (o @ t)
        o /= np.linalg.norm(o)
        u = np.cross(t, o)
        tw = math.radians(38 if i % 2 else -38)
        side = u * math.cos(tw) + o * math.sin(tw)
        nor = np.cross(side, t)
        ring = np.stack([np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.8 * L, np.sin(a) * w], 1)
        d = np.roll(ring, -1, 0) - np.roll(ring, 1, 0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        q = np.stack([d[:, 1], -d[:, 0]], 1)
        k = len(V) * A * B
        X = (
            c
            + ring[:, None, 0, None] * t
            + ring[:, None, 1, None] * side
            + np.cos(b)[None, :, None] * wire * (q[:, None, 0, None] * t + q[:, None, 1, None] * side)
            + np.sin(b)[None, :, None] * wire * 0.8 * nor
        )
        V.append(X.reshape(-1, 3))
        idx = lambda x, y: k + x % A * B + y % B
        F += [(idx(x, y), idx(x + 1, y), idx(x + 1, y + 1), idx(x, y + 1)) for x in range(A) for y in range(B)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.vstack(V).tolist(), [], F)
    me.polygons.foreach_set('use_smooth', [True] * len(F))
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    m = bpy.data.materials.new('Silver')
    m.use_nodes = True
    p = m.node_tree.nodes['Principled BSDF']
    p.inputs['Base Color'].default_value = (0.8, 0.81, 0.83, 1)
    p.inputs['Metallic'].default_value = 1
    p.inputs['Roughness'].default_value = 0.22
    me.materials.append(m)
    return ob
