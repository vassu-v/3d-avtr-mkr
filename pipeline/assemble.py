# blender -b -P assemble.py : painted head, chain, shoes, arms and clothes as separate objects -> work/1-assembled.blend
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, work, out, char
import bpy, math, pickle, numpy as np
from mathutils import Vector, Matrix
import arms
from parts.shoes import make_shoe
from parts.chain import make_chain

bpy.ops.wm.read_factory_settings(use_empty=True)
O = bpy.data.objects
sc = bpy.context.scene
H = CFG['height']
lin = lambda c: [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in (v / 255 for v in c)]


def mat(n, rgb, rough=0.85, metal=0, spec=0.25, img=None, two=True):
    m = bpy.data.materials.new(n)
    m.use_nodes = True
    p = m.node_tree.nodes['Principled BSDF']
    p.inputs['Base Color'].default_value = (*lin(rgb), 1)
    p.inputs['Roughness'].default_value = rough
    p.inputs['Metallic'].default_value = metal
    p.inputs['Specular IOR Level'].default_value = spec
    m.use_backface_culling = not two
    if img:
        t = m.node_tree.nodes.new('ShaderNodeTexImage')
        t.image = bpy.data.images.load(img)
        t.extension = 'EXTEND'
        m.node_tree.links.new(t.outputs['Color'], p.inputs['Base Color'])
    return m


# ---- head: the neck gets slimmer so it fits inside a collar
hd = np.load(work('head-uv.npz'))
V = hd['V'].astype('f8')
F = hd['F']
hz = V[:, 2]
nk = V[np.abs(hz - 0.79 * H) < 0.006]
nc = (nk.min(0) + nk.max(0)) / 2
f_ = np.clip((0.778 * H - hz) / (0.03 * H), 0, 1)
f_ = f_ * f_ * (3 - 2 * f_)
V[:, :2] = nc[:2] + (V[:, :2] - nc[:2]) * (1 - CFG['head']['slim_neck'] * f_)[:, None]
me = bpy.data.meshes.new('Head')
me.from_pydata(V.tolist(), [], F.tolist())
me.uv_layers.new(name='UV').data.foreach_set('uv', hd['UV'].reshape(-1).astype('f4'))
me.polygons.foreach_set('use_smooth', [True] * len(F))
me.materials.append(mat('Head', (255, 255, 255), 0.6, 0, 0.3, work('head-color.png')))
ob = O.new('Head', me)
sc.collection.objects.link(ob)
ob.shape_key_add(name='Basis')
ob.shape_key_add(name='UnderCap', from_mix=False).value = 0
# ---- chain: laid on the neck by shooting rays at it
from mathutils.bvhtree import BVHTree

bv = BVHTree.FromPolygons(V.tolist(), F.tolist())
nk = V[np.abs(V[:, 2] - 0.775 * H) < 0.006]
cx, cy = ((nk[:, 0].min() + nk[:, 0].max()) / 2, (nk[:, 1].min() + nk[:, 1].max()) / 2)
pts = []
for t in np.linspace(0, 2 * math.pi, 160, endpoint=False):
    dr = Vector((math.sin(t), -math.cos(t), 0))
    zz = 0.771 * H - 0.014 * math.cos(t)
    h = bv.ray_cast(Vector((cx, cy, zz)) + dr * 0.4, -dr)[0]
    pts.append((h or Vector((cx, cy, zz)) + dr * 0.07) + dr * 0.0026)
make_chain('Chain', np.array([list(p) for p in pts]), link=0.0098, wire=0.00135, ref=(cx, cy, 0.77 * H))
# ---- shoes
J = CFG['shoes']
SC = {k: tuple(v) for (k, v) in J['colours'].items()}
SC['skin'] = tuple(CFG['colours']['skin'])
for sg, n in ((1, 'L'), (-1, 'R')):
    ob = make_shoe('Shoe' + n, 'low', SC, J['length'], J['width'], J['height'], J['ankle'])
    m4 = Matrix.Translation((J['at'][0], J['at'][1], 0)) @ Matrix.Rotation(J['turn'], 4, 'Z')
    m4 = Matrix.Diagonal((-1, 1, 1, 1)) @ m4 if sg < 0 else m4
    ob.data.transform(m4)
    if sg < 0:
        ob.data.flip_normals()
    ob.matrix_world = Matrix.Identity(4)
    ob.data.update()
    ob.name = 'Shoe' + n
K_ = CFG['colours']
SK = K_['skin']
M = dict(
    Tee=mat('TeeCloth', K_['shirt'], 0.9, img=work('tee-print.png')),
    TeeTrim=mat('TeeTrim', K_['shirt_trim'], 0.9),
    Hoodie=mat('HoodieCloth', K_['hoodie'], 0.95),
    Rib=mat('Ribbing', K_['ribbing'], 0.95),
    Pocket=0,
    Strings=mat('Cord', K_['cord'], 0.85),
    Metal=mat('ZipMetal', K_['metal'], 0.35, 0.75, 0.5),
    ZipTape=mat('ZipTape', K_['zip_tape'], 0.9),
    Trousers=mat('TrouserCloth', K_['trousers'], 0.85),
    TrouserTrim=0,
    Stripe=mat('Stripe', K_['stripe'], 0.8),
)
skin = mat('ArmSkin', SK, 0.62, 0, 0.3)
M.update(
    Cap=mat('CapCloth', K_['cap'], 0.85, img=work('cap-print.png')),
    CapTrim=mat('CapStitch', K_['cap_stitch'], 0.85),
    CapMetal=M['Metal'],
)
nail = mat('Nail', K_['nail'], 0.45, 0, 0.4)
M['Feet'] = skin
M['ToeNails'] = nail
M['Lining'] = mat('LiningCloth', K_['lining'], 0.95)
M['Pocket'] = M['HoodDown'] = M['Hoodie']
M['CuffL'] = M['CuffR'] = M['Rib']
M['TrouserTrim'] = M['Trousers']
# centre x, centre z, size of the printed square in metres
D = pickle.load(open(work('clothes.pkl'), 'rb'))
_p = CFG['clothes'].get('shirt_print') or dict(centre=[0, 1.083], square=0.3)
PRINT = (*_p['centre'], _p['square'])
K = pickle.load(open(work('cap.pkl'), 'rb'))
nc = K.pop('nc')
full = K.pop('full')
D.update(K)
D.update(pickle.load(open(work('feet.pkl'), 'rb')))
_c = CFG['cap'].get('icon') or dict(centre=[0, 1.598], square=0.122)
CP = (*_c['centre'], _c['square'])
for n, (V, F) in D.items():
    me = bpy.data.meshes.new(n)
    me.from_pydata([tuple(map(float, v)) for v in V], [], [list(map(int, f)) for f in F])
    me.materials.append(M[n])
    me.polygons.foreach_set('use_smooth', [n != 'Metal'] * len(F))
    o = O.new(n, me)
    sc.collection.objects.link(o)
    if n in ('TeeTrim', 'Rib', 'CuffL', 'CuffR', 'TrouserTrim', 'Pocket', 'Strings', 'Stripe', 'ZipTape', 'Metal'):
        import bmesh

        b = bmesh.new()
        b.from_mesh(me)
        if n not in ('Stripe', 'ZipTape', 'Pocket'):
            bmesh.ops.recalc_face_normals(b, faces=b.faces)
        b.to_mesh(me)
        b.free()
    if n in ('CapTrim', 'CapMetal'):
        import bmesh

        b = bmesh.new()
        b.from_mesh(me)
        bmesh.ops.recalc_face_normals(b, faces=b.faces)
        b.to_mesh(me)
        b.free()
    # opened by a hand
    if n in ('Pocket', 'Strings'):
        PL = np.load(work('pocket.npz'))[n + 'Lift']
        o.shape_key_add(name='Basis')
        kb = o.shape_key_add(name='HandsIn', from_mix=False)
        kb.data.foreach_set('co', (np.array(V) + PL).astype('f4').ravel())
        kb.value = 0
    if n in ('Tee', 'Cap'):
        PR = PRINT if n == 'Tee' else CP
        me.update()
        u = me.uv_layers.new(name='UV')
        co = np.array([v.co for v in me.vertices])
        for p in me.polygons:
            c = np.array(p.center)
            f = (
                c[1] < -0.02 and abs(c[0]) < 0.13 and (p.normal.y < -0.2)
                if n == 'Tee'
                else c[1] < -0.05 and abs(c[0]) < 0.075 and (max(p.vertices) < nc)
            )
            for l in p.loop_indices:
                q = co[me.loops[l].vertex_index]
                u.data[l].uv = ((q[0] - PR[0]) / PR[2] + 0.5, (q[2] - PR[1]) / PR[2] + 0.5) if f else (0.01, 0.01)
# hair pressed under the cap
from mathutils.bvhtree import BVHTree

cv, cf = D['Cap']
cb = BVHTree.FromPolygons([tuple(map(float, v)) for v in full[0]], [tuple(map(int, f)) for f in full[1]])
hob = O['Head']
kk = hob.data.shape_keys.key_blocks
hv = np.array([v.co for v in kk['Basis'].data])
zr = lambda y: np.interp(y, *CFG['cap']['rim'])
c0 = Vector((0, CFG['cap']['centre_y'], CFG['cap']['press_from']))
new = hv.copy()
cnt = 0
for i, v in enumerate(hv):
    r_ = zr(v[1])
    if v[2] < r_ - 0.045:
        continue
    d = Vector(v) - c0
    l = d.length
    w = min(max((v[2] - (r_ - 0.045)) / 0.045, 0), 1)
    w = w * w * (3 - 2 * w)
    dd = d.copy()
    dd.z = max(dd.z, 0.004)
    h = cb.ray_cast(c0, dd.normalized())[0]
    if h is None:
        continue
    lim = (h - c0).length - 0.006
    if l > lim:
        new[i] = np.array(c0 + d * (1 + (lim / l - 1) * w))
        cnt += 1
kk['UnderCap'].data.foreach_set('co', new.astype('f4').ravel())
print('hair pressed', cnt, 'of', len(hv))
AR = CFG['arm']
S = np.array(AR['shoulder'], float)
W = np.array(AR['wrist'], float)
AX = (W - S) / np.linalg.norm(W - S)
L = AR['hand_length']
ob, GW, J = arms.make('ArmL', L, AR['radius'][0][-1] + 0.015, [skin, nail])
q = Vector((0, 0, -1)).rotation_difference(Vector(AX)).to_matrix().to_4x4()
m4 = Matrix.Translation(Vector(W)) @ q
co = np.array([m4 @ v.co for v in ob.data.vertices])
ob.data.vertices.foreach_set('co', co.astype('f4').ravel())
ob.data.update()
r = ob.copy()
r.data = ob.data.copy()
r.name = 'ArmR'
sc.collection.objects.link(r)
r.data.transform(Matrix.Diagonal((-1, 1, 1, 1)))
r.data.flip_normals()
JW = {f: np.array([m4 @ Vector(p) for p in a]) for (f, a) in J.items()}
np.savez(work('arm.npz'), **{'w_' + k: v for (k, v) in GW.items()}, **{'j_' + k: v for (k, v) in JW.items()})
# head size
HS = CFG['head']['scale']
HC = np.array(CFG['head']['pivot'], float)
HF = CFG['head']['scale_from']
for n in ('Head', 'Chain', 'Cap', 'CapTrim', 'CapMetal'):
    m = O[n].data
    for kb in [m.vertices] if not m.shape_keys else [m.vertices] + [k.data for k in m.shape_keys.key_blocks]:
        v = np.empty(len(kb) * 3, 'f4')
        kb.foreach_get('co', v)
        v = v.reshape(-1, 3)
        t = np.clip((v[:, 2] - HF) / 0.05, 0, 1)
        t = t * t * (3 - 2 * t)
        v = HC + (v - HC) * (1 + (HS - 1) * t)[:, None]
        kb.foreach_set('co', v.astype('f4').ravel())
    m.update()
print('ARM verts', len(co), 'tip', co[:, 2].min().round(3))
bpy.ops.wm.save_as_mainfile(filepath=work('1-assembled.blend'))
print('BUILT', {o.name: len(o.data.polygons) for o in O if o.type == 'MESH'})
