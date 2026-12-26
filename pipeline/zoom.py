# close-up pictures, used by check.py: blender -b x.blend -P zoom.py -- outprefix "parts;angle;tilt;x,y,z;distance;clay;Clip@fraction;Key=1,blink=1" ...
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, work, out, char
import bpy, math, numpy as np
from mathutils import Vector, Matrix

EI = np.load(work('eyes.npz')) if os.path.exists(work('eyes.npz')) else None
a = sys.argv[sys.argv.index('--') + 1 :]
out = a[0]
sc = bpy.context.scene
O = bpy.data.objects
w = bpy.data.worlds.new('w')
sc.world = w
w.use_nodes = True
b = w.node_tree.nodes['Background']
b.inputs[0].default_value = (0.8, 0.84, 0.92, 1)
b.inputs[1].default_value = 0.55
for e, p, s in ((95, (-2, -3, 3), 1.2), (28, (2.6, -2, 1.6), 2), (80, (1, 3, 3), 1.5)):
    l = bpy.data.lights.new('l', 'AREA')
    l.energy = e
    l.size = s
    o = O.new('l', l)
    o.location = p
    o.rotation_euler = (Vector((0, 0, 1.1)) - Vector(p)).to_track_quat('-Z', 'Y').to_euler()
    sc.collection.objects.link(o)
cam = O.new('c', bpy.data.cameras.new('c'))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.lens = 70
cam.data.clip_start = 0.01
sc.render.engine = [
    i.identifier for i in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items if 'EEVEE' in i.identifier
][0]
sc.eevee.taa_render_samples = 16
sc.view_settings.view_transform = 'Standard'
sc.render.resolution_x = sc.render.resolution_y = 600
clay = bpy.data.materials.new('clay')
clay.use_nodes = True
clay.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.45, 0.45, 0.47, 1)
clay.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = 0.55
for n, q in enumerate(a[1:]):
    q = q.split(';')
    q += ['0', 'Idle@0'][len(q) - 5 :] if len(q) < 7 else []
    m, an, el, t, d, c, cl = q[:7]
    if 'Rig' in O:
        ac = bpy.data.actions[cl.split('@')[0]]
        O['Rig'].animation_data.action = ac
        sc.frame_set(round(float(cl.split('@')[1]) * ac.frame_range[1]))
    c = c or '0'
    on = set(m.split('+'))
    hood = 'hoodie' in on
    vis = dict(
        Tee=not hood,
        TeeTrim=not hood,
        TeeNeck=hood,
        TeeCollar=hood,
        ArmL=not hood or 'HandL' not in O,
        ArmR=not hood or 'HandL' not in O,
        HandL=hood,
        HandR=hood,
        Rib=hood,
        Lining=hood,
        Pocket=hood,
        Strings=hood,
        Metal=hood,
        ZipTape=hood,
        Hoodie=hood,
        CuffL=hood,
        CuffR=hood,
        HoodDown=hood,
        Cap='cap' in on,
        CapTrim='cap' in on,
        CapMetal='cap' in on,
        Chain='chain' in on,
        ShoeL='bare' not in on,
        ShoeR='bare' not in on,
        Feet='bare' in on,
        ToeNails='bare' in on,
    )
    for k, v in vis.items():
        if k in O:
            O[k].hide_render = not v
    if O['Head'].data.shape_keys:
        O['Head'].data.shape_keys.key_blocks['UnderCap'].value = 1.0 if 'cap' in on else 0.0
    ky = dict((p.split('=') for p in q[7].split(','))) if len(q) > 7 and q[7] else {}
    for o_ in O:
        if o_.type == 'MESH' and o_.data.shape_keys:
            for kb in o_.data.shape_keys.key_blocks:
                if kb.name not in ('Basis', 'UnderCap') or (kb.name == 'UnderCap' and 'UnderCap' in ky):
                    kb.slider_max = 3
                    kb.value = float(ky.get(kb.name, 0))
    if 'EyeL' in O:
        for s_ in 'LR':
            up, dn = (float(EI[s_ + '_' + k_]) for k_ in ('up', 'dn'))
            C_ = Vector(EI[s_ + '_C'])
            bl = float(ky.get('blink', ky.get('blink' + s_, 0)))
            sq = float(ky.get('squint', 0))
            close = lambda n_, a_: (
                setattr(
                    O[n_],
                    'matrix_world',
                    Matrix.Translation(C_) @ Matrix.Rotation(a_, 4, 'X') @ Matrix.Translation(-C_),
                )
                if n_ in O
                else None
            )
            a_ = bl * (up - dn - 0.12) - float(ky.get('wide', 0)) * 0.12 + sq * 0.12
            close('LidUp' + s_, a_)
            close('Lash' + s_, a_)
            close('LidLow' + s_, -sq * 0.28 - bl * 0.05)
            close('Eye' + s_, 0)
    sc.view_layers[0].material_override = clay if c == '1' else None
    t = Vector([float(x) for x in t.split(',')])
    d = float(d)
    r = math.radians(float(an))
    e = math.radians(float(el))
    cam.location = t + Vector((math.sin(r) * math.cos(e), -math.cos(r) * math.cos(e), math.sin(e))) * d
    cam.rotation_euler = (t - cam.location).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = f'{out}-{n:02d}.png'
    bpy.ops.render.render(write_still=True)
