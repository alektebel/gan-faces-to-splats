"""Show the low-poly heads (glb/*_lod.glb), loaded back from the exported files.
Rows: front, 3/4, profile, and the bare wireframe.   GUI: blender --python blender_lod.py
Headless: blender -b --python blender_lod.py -- previews/lowpoly.png"""
import bpy, glob, os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
if bpy.app.background: bpy.ops.wm.read_factory_settings(use_empty=True)
else:
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
scene = bpy.context.scene
clay = bpy.data.materials.new('clay'); clay.diffuse_color = (0.78, 0.76, 0.74, 1)
wire = bpy.data.materials.new('wire'); wire.diffuse_color = (0.05, 0.05, 0.06, 1)
DX, DZ = 30.0, 38.0
files = sorted(glob.glob(os.path.join(HERE, 'glb', '*_lod.glb')))
for i, path in enumerate(files):
    bpy.ops.import_scene.gltf(filepath=path)
    obj = next(o for o in bpy.context.selected_objects if o.type == 'MESH'); obj.name = os.path.basename(path)[:-4]
    x = (i - (len(files) - 1) / 2) * DX
    for row, angle in enumerate((0, 40, 90, 40)):
        o = obj if row == 0 else obj.copy()
        if row: scene.collection.objects.link(o)
        o.rotation_mode = 'XYZ'; o.location = (x, 0, -row * DZ); o.rotation_euler[2] += math.radians(angle)
        if row == 3:                                   # wireframe row: untextured clay with the edges drawn on top
            o.data = obj.data.copy(); o.data.materials.clear(); o.data.materials.append(clay); o.data.materials.append(wire)
            for p in o.data.polygons: p.use_smooth = False
            m = o.modifiers.new('wire', 'WIREFRAME'); m.thickness = 0.09; m.use_replace = False; m.material_offset = 1
    print(f'LOD {obj.name}: {len(obj.data.vertices)} vertices, {sum(len(p.vertices) - 2 for p in obj.data.polygons)} triangles')
cam = bpy.data.objects.new('Cam', bpy.data.cameras.new('Cam')); scene.collection.objects.link(cam)
cam.data.type = 'ORTHO'; cam.data.ortho_scale = DX * len(files) + 4; cam.data.clip_end = 1000
cam.location = (0, -200, -1.5 * DZ - 2); cam.rotation_euler = (math.radians(90), 0, 0); scene.camera = cam
scene.render.engine = 'BLENDER_WORKBENCH'
sh = scene.display.shading; sh.light = 'FLAT'; sh.color_type = 'TEXTURE'
scene.render.resolution_x, scene.render.resolution_y = 2400, int(2400 * (4 * DZ + 4) / (DX * len(files) + 4))
if args:
    scene.render.filepath = os.path.join(HERE, args[0]); bpy.ops.render.render(write_still=True)
else:
    def setup():
        for area in bpy.context.screen.areas:
            if area.type == 'VIEW_3D':
                sp = area.spaces[0]; sp.shading.type = 'SOLID'; sp.shading.light = 'FLAT'; sp.shading.color_type = 'TEXTURE'
                sp.overlay.show_floor = False; sp.clip_end = 2000
                with bpy.context.temp_override(area=area, region=area.regions[-1]): bpy.ops.view3d.view_all()
    bpy.app.timers.register(setup, first_interval=0.5)
