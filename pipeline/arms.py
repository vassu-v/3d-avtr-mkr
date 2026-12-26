# one mesh from the upper arm to the fingertips (Blender): hand field with a forearm profile on top
from common import CFG
import math, bpy, numpy as np
from mathutils import Vector, Matrix
from parts import hands as ph

# distance up from the wrist, radius
PROF = CFG['arm']['radius']


class Arm(ph._Hand):
    def __init__(s, L, top):
        s.L = L
        super().__init__(PROF[1][0] / L, top / L)

    def palm(s, p):
        # widen the wrist tube going up
        z = p[:, 2] * s.L
        w = np.interp(z, *PROF)
        w0 = s.wr
        b = w / s.L - w0
        if np.all(b == 0):
            return super().palm(p)
        q = p.copy()
        rr = np.linalg.norm(p[:, :2], axis=1)
        k = w0 / (w0 + b)
        up = p[:, 2] > 0
        q[up, :2] *= k[up, None]
        d = super().palm(q)
        d[up] /= np.maximum(k[up], 0.3)
        return d


def make(name, L, top, mats, step=0.0252):
    h = Arm(L, top)
    v, F, e = ph._surface(h, step)
    W = ph._weights(h, v, e)
    mi = [0] * len(F)
    VV = [v]
    n = len(v)
    tips = {}
    for f in ph.ALL:
        nv, nf = ph._nail(h, f)
        F += [[i + n for i in q] for q in nf]
        mi += [1] * len(nf)
        tips[f] = range(n, n + len(nv))
        VV.append(nv)
        n += len(nv)
    co = np.vstack(VV) * L
    me = bpy.data.meshes.new(name)
    me.from_pydata(co.tolist(), [], F)
    [me.materials.append(m) for m in mats]
    me.polygons.foreach_set('material_index', mi)
    me.polygons.foreach_set('use_smooth', [True] * len(F))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    G = {g: np.r_[W[g], np.zeros(n - len(v))] for g in W}
    for f in ph.ALL:
        G[f + '3'][list(tips[f])] = 1
    return (ob, G, {f: np.array(h.J[f]) * L for f in ph.ALL})
