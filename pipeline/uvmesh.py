# blender -b -P uvmesh.py -- in.npz out.npz out.blend tris : decimate + UV, keep colours
import bpy, sys, numpy as np
from mathutils.kdtree import KDTree

a, o, bl, n = sys.argv[sys.argv.index('--') + 1 :][:4]
d = np.load(a)
bpy.ops.wm.read_factory_settings(use_empty=True)
me = bpy.data.meshes.new('body')
me.from_pydata(d['V'].tolist(), [], d['F'].tolist())
ob = bpy.data.objects.new('body', me)
bpy.context.scene.collection.objects.link(ob)
bpy.context.view_layer.objects.active = ob
ob.select_set(True)
m = ob.modifiers.new('d', 'DECIMATE')
m.ratio = min(1, int(n) / len(d['F']))
m.use_collapse_triangulate = True
bpy.ops.object.modifier_apply(modifier='d')
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(angle_limit=0.65, island_margin=0.002)
bpy.ops.uv.pack_islands(margin=0.002)
bpy.ops.object.mode_set(mode='OBJECT')
me.shade_smooth()
nv = len(me.vertices)
V = np.empty(nv * 3, 'f4')
me.vertices.foreach_get('co', V)
V = V.reshape(-1, 3)
N = np.empty(nv * 3, 'f4')
me.vertices.foreach_get('normal', N)
F = np.empty(len(me.loops), 'i4')
me.loops.foreach_get('vertex_index', F)
U = np.empty(len(me.loops) * 2, 'f4')
me.uv_layers.active.data.foreach_get('uv', U)
k = KDTree(len(d['V']))
[k.insert(p, i) for (i, p) in enumerate(d['V'].tolist())]
k.balance()
C = d['C'][[k.find(p)[1] for p in V.tolist()]]
np.savez(o, V=V, N=N.reshape(-1, 3), F=F.reshape(-1, 3).astype('i8'), UV=U.reshape(-1, 3, 2), C=C)
bpy.ops.wm.save_as_mainfile(filepath=bl)
print('UVMESH', nv, len(F) // 3)
