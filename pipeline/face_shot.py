# blender -b work/1-assembled.blend -P face_shot.py : flat front picture of the head, 1500 px = 0.30 m, for reading eye, brow and mouth positions
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, HEAD_K, on_head, work, out, char
import bpy, math
from mathutils import Vector
import json

sc = bpy.context.scene
O = bpy.data.objects
for o in O:
    if o.type == 'MESH':
        o.hide_render = o.name != 'Head'
m = O['Head'].data.materials[0]
nt = m.node_tree
t = next((n for n in nt.nodes if n.type == 'TEX_IMAGE'))
e = nt.nodes.new('ShaderNodeEmission')
nt.links.new(t.outputs['Color'], e.inputs['Color'])
out = next((n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL'))
nt.links.new(e.outputs[0], out.inputs['Surface'])
c = O.new('c', bpy.data.cameras.new('c'))
sc.collection.objects.link(c)
sc.camera = c
c.data.type = 'ORTHO'
c.data.ortho_scale = 0.3 * HEAD_K  # the face always fills the picture the same way
c.location = (0, -2, on_head([0, 0, CFG['face']['centre_z']])[2])
c.rotation_euler = (math.pi / 2, 0, 0)
sc.render.engine = [
    i.identifier for i in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items if 'EEVEE' in i.identifier
][0]
sc.view_settings.view_transform = 'Standard'
sc.render.resolution_x = sc.render.resolution_y = 1500
sc.render.filter_size = 0.5
w = bpy.data.worlds.new('w')
w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (0.5, 0.5, 0.5, 1)
sc.world = w
if O['Head'].data.shape_keys:
    O['Head'].data.shape_keys.key_blocks['UnderCap'].value = 0
sc.render.filepath = work('face-front.png')
bpy.ops.render.render(write_still=True)
import numpy as np

h = O['Head'].data
v = np.empty(len(h.vertices) * 3)
h.vertices.foreach_get('co', v)
f = np.array([p.vertices[:] for p in h.polygons])
np.savez(work('face-head.npz'), V=v.reshape(-1, 3), F=f)
