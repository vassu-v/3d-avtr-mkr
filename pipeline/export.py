# blender -b work/3-rigged.blend -P export.py -> finished/my-character.glb with skeleton, movements and expressions
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, work, out, char
import bpy

O = bpy.data.objects
for i in bpy.data.images:
    if i.size[0] > 2048:
        i.scale(2048, 2048)
SKIP = (
    {'Tee', 'TeeTrim', 'ArmL', 'ArmR', 'Cap', 'CapTrim', 'CapMetal', 'Chain', 'Feet', 'ToeNails'}
    if CFG.get('one_outfit') == 'hoodie'
    else set()
)
bpy.ops.object.select_all(action='DESELECT')
for o in O:
    o.select_set(o.type in ('MESH', 'ARMATURE') and o.name not in SKIP)
bpy.ops.export_scene.gltf(
    filepath=out('my-character.glb'),
    export_format='GLB',
    use_selection=True,
    export_image_format='JPEG',
    export_image_quality=88,
    export_morph_normal=False,
    export_animations=True,
    export_animation_mode='ACTIONS',
    export_force_sampling=True,
    export_optimize_animation_size=True,
    export_def_bones=False,
    export_skins=True,
    export_yup=True,
)
print('EXPORTED')
