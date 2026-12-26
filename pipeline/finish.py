# blender -b work/3-rigged.blend -P finish.py : tidy, self-contained Blender file and one picture
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, work, out, char
import bpy
from mathutils import Vector

O = bpy.data.objects
sc = bpy.context.scene
SETS = {
    'Body': [
        'Head',
        'EyeL',
        'EyeR',
        'LidUpL',
        'LidUpR',
        'LidLowL',
        'LidLowR',
        'LashL',
        'LashR',
        'MouthBag',
        'TeethUp',
        'TeethLow',
        'Tongue',
        'Trousers',
        'TrouserTrim',
        'Stripe',
    ],
    'T-shirt outfit': ['Tee', 'TeeTrim', 'ArmL', 'ArmR'],
    'Hoodie outfit': [
        'Hoodie',
        'HoodDown',
        'Rib',
        'CuffL',
        'CuffR',
        'Pocket',
        'Strings',
        'Metal',
        'ZipTape',
        'Lining',
        'TeeNeck',
        'TeeCollar',
        'HandL',
        'HandR',
    ],
    'Cap (set UnderCap to 1 on Head)': ['Cap', 'CapTrim', 'CapMetal'],
    'Chain': ['Chain'],
    'Shoes': ['ShoeL', 'ShoeR'],
    'Bare feet': ['Feet', 'ToeNails'],
    'Skeleton': ['Rig'],
}
done = set()
for n, L in SETS.items():
    c = bpy.data.collections.new(n)
    sc.collection.children.link(c)
    for k in L:
        o = O[k]
        [q.objects.unlink(o) for q in list(o.users_collection)]
        c.objects.link(o)
        done.add(k)
        o.hide_render = o.hide_viewport = False
left = [o.name for o in O if o.name not in done and o.type == 'MESH']
print('not sorted', left)
hide = ('T-shirt outfit', 'Cap (set UnderCap to 1 on Head)', 'Bare feet')
if CFG.get('one_outfit') == 'hoodie':
    hide += ('Chain',)
for n in hide:
    c = bpy.data.collections[n]
    c.hide_viewport = c.hide_render = True
lc = bpy.data.collections.new('Camera and lights')
sc.collection.children.link(lc)
for n, e, p, s in (('Key', 95, (-2, -3, 3), 1.2), ('Fill', 28, (2.6, -2, 1.6), 2), ('Back', 80, (1, 3, 3), 1.5)):
    l = bpy.data.lights.new(n, 'AREA')
    l.energy = e
    l.size = s
    o = O.new(n, l)
    o.location = p
    o.rotation_euler = (Vector((0, 0, 1.1)) - Vector(p)).to_track_quat('-Z', 'Y').to_euler()
    lc.objects.link(o)
c = O.new('Camera', bpy.data.cameras.new('Camera'))
c.data.lens = 85
top = max((O['Head'].matrix_world @ v.co).z for v in O['Head'].data.vertices)
k = max(top / 1.603, 0.6)  # the picture was framed for a head that ends at 1.603 m
c.location = Vector((0.5, -4.1, 1.05)) * k
c.rotation_euler = (Vector((0, 0, 0.8 * k)) - c.location).to_track_quat('-Z', 'Y').to_euler()
lc.objects.link(c)
sc.camera = c
w = bpy.data.worlds.new('Soft light')
w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (0.8, 0.84, 0.92, 1)
w.node_tree.nodes['Background'].inputs[1].default_value = 0.55
sc.world = w
sc.view_settings.view_transform = 'Standard'
sc.render.resolution_x, sc.render.resolution_y = (1080, 1350)
O['Rig'].animation_data.action = bpy.data.actions['Idle']
O['Rig'].show_in_front = True
sc.frame_start = 0
sc.frame_end = 149
sc.frame_set(0)
bpy.ops.outliner.orphans_purge(do_recursive=True)
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=out('my-character.blend'), compress=True)
print(
    'FINISHED images packed',
    [(i.name, bool(i.packed_file)) for i in bpy.data.images if i.size[0]],
    len(bpy.data.actions),
    'movements',
)
sc.render.filepath = out('preview.png')
sc.render.engine = [
    i.identifier for i in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items if 'EEVEE' in i.identifier
][0]
O['Rig'].animation_data.action = bpy.data.actions['Peace']
sc.frame_set(45)
O['Head'].data.shape_keys.key_blocks['BigSmile'].value = 1
for n in ('MouthBag', 'TeethLow', 'Tongue'):
    O[n].data.shape_keys.key_blocks['BigSmile'].value = 1
bpy.ops.render.render(write_still=True)
