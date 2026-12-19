"""Show the fitted ICT-FaceKit meshes (fitted/*.obj) in Blender: one column per face; rows = front, 3/4, profile.
GUI:      blender --python blender_meshes.py [-- neutral]
Headless: blender -b --python blender_meshes.py -- out.png [neutral]     ('neutral' = identity only, no expression)"""
import bpy, glob, os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
neutral = 'neutral' in args; out = next((a for a in args if a.endswith('.png')), None)
files = sorted(f for f in glob.glob(os.path.join(HERE, 'fitted', '*.obj')) if f.endswith('_neutral.obj') == neutral)
if bpy.app.background:
    bpy.ops.wm.read_factory_settings(use_empty=True)
else:                                   # in the GUI a factory reset breaks the import operator's context
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
scene = bpy.context.scene
DX, DZ, ANGLES = 30.0, 38.0, (0, 40, 90)      # ICT units are centimetres
for i, path in enumerate(files):
    bpy.ops.wm.obj_import(filepath=path)
    obj = bpy.context.selected_objects[0]; obj.name = os.path.basename(path)[:-4]
    for p in obj.data.polygons: p.use_smooth = True
    obj.data.materials.clear()
    for row, angle in enumerate(ANGLES):
        o = obj if row == 0 else obj.copy()
        if row: scene.collection.objects.link(o)
        o.location = ((i - (len(files) - 1) / 2) * DX, 0, -row * DZ)
        o.rotation_euler[2] = math.radians(angle)
cam = bpy.data.objects.new('Cam', bpy.data.cameras.new('Cam')); scene.collection.objects.link(cam)
cam.data.type = 'ORTHO'; cam.data.ortho_scale = DX * len(files) + 4
cam.location = (0, -200, -DZ - 2); cam.rotation_euler = (math.radians(90), 0, 0); cam.data.clip_end = 1000; scene.camera = cam
scene.render.engine = 'BLENDER_WORKBENCH'
sh = scene.display.shading; sh.light = 'STUDIO'; sh.color_type = 'SINGLE'; sh.single_color = (0.80, 0.72, 0.66)
sh.show_cavity = True; sh.show_shadows = False
scene.render.resolution_x, scene.render.resolution_y = 2400, int(2400 * (3 * DZ + 4) / (DX * len(files) + 4))
scene.render.film_transparent = False
if out:
    scene.render.filepath = os.path.join(HERE, out); bpy.ops.render.render(write_still=True)
