"""Load every Idol splat in splats/ into Blender as a coloured point cloud, laid out in a row.
GUI:      blender --python blender_show.py
Headless: blender -b --python blender_show.py -- render.png
Points only: positions and base colour of each Gaussian (no scale/rotation), opacity > 0.3."""
import bpy, glob, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SPACING, RADIUS = 1.25, 0.0022

def read_ply(path):
    with open(path, 'rb') as f:
        names, n = [], 0
        while True:
            line = f.readline().decode().strip()
            if line.startswith('element vertex'): n = int(line.split()[-1])
            elif line.startswith('property'): names.append(line.split()[-1])
            elif line == 'end_header': break
        return np.frombuffer(f.read(), dtype=[(k, '<f4') for k in names], count=n)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

mat = bpy.data.materials.new('SplatColour'); mat.use_nodes = True
nt = mat.node_tree; nt.nodes.clear()
attr = nt.nodes.new('ShaderNodeAttribute'); attr.attribute_name = 'Col'
emit = nt.nodes.new('ShaderNodeEmission'); out = nt.nodes.new('ShaderNodeOutputMaterial')
nt.links.new(attr.outputs['Color'], emit.inputs['Color']); nt.links.new(emit.outputs[0], out.inputs['Surface'])

ng = bpy.data.node_groups.new('SplatPoints', 'GeometryNodeTree')
ng.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
gi, go = ng.nodes.new('NodeGroupInput'), ng.nodes.new('NodeGroupOutput')
m2p = ng.nodes.new('GeometryNodeMeshToPoints'); m2p.inputs['Radius'].default_value = RADIUS
setm = ng.nodes.new('GeometryNodeSetMaterial'); setm.inputs['Material'].default_value = mat
ng.links.new(gi.outputs[0], m2p.inputs['Mesh']); ng.links.new(m2p.outputs[0], setm.inputs['Geometry'])
ng.links.new(setm.outputs[0], go.inputs[0])

SPLATS = os.environ.get('SPLATS', 'splats')   # folder of .ply files; frames go to frames_<folder>
files = sorted(glob.glob(os.path.join(HERE, SPLATS, '*.ply')))
for i, path in enumerate(files):
    v = read_ply(path)
    v = v[1 / (1 + np.exp(-v['opacity'])) > 0.3]
    # PLY is y-down with the face looking along x; Blender is z-up. Face ends up looking along -Y.
    xyz = np.stack([v['z'], -v['x'], -v['y']], 1).astype(np.float32)
    rgb = np.clip(0.5 + 0.2820948 * np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], 1), 0, 1)
    name = os.path.basename(path)[:-4]
    mesh = bpy.data.meshes.new(name); mesh.vertices.add(len(xyz))
    mesh.vertices.foreach_set('co', xyz.ravel())
    col = mesh.attributes.new('Col', 'FLOAT_COLOR', 'POINT')
    col.data.foreach_set('color', np.concatenate([rgb ** 2.2, np.ones((len(rgb), 1))], 1).astype(np.float32).ravel())
    obj = bpy.data.objects.new(name, mesh); scene.collection.objects.link(obj)
    obj.location = ((i - (len(files) - 1) / 2) * SPACING, 0, 0)
    obj.modifiers.new('points', 'NODES').node_group = ng

world = bpy.data.worlds.new('W'); scene.world = world; world.use_nodes = True
world.node_tree.nodes['Background'].inputs[0].default_value = (0.05, 0.05, 0.06, 1)
cam = bpy.data.objects.new('Cam', bpy.data.cameras.new('Cam')); scene.collection.objects.link(cam)
cam.data.type = 'ORTHO'; cam.data.ortho_scale = SPACING * len(files) + 0.3
cam.location = (0, -5, 3.2); cam.rotation_euler = (np.radians(57), 0, 0); scene.camera = cam
scene.render.resolution_x, scene.render.resolution_y = 2400, 700

args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
if args and args[0] == 'turntable':
    # close-up of each face in turn, one full rotation each: frames/NNNN.png
    n = int(args[1]) if len(args) > 1 else 96
    scene.render.engine = 'CYCLES'; scene.cycles.samples = 6
    scene.render.resolution_x = scene.render.resolution_y = 720
    cam.data.ortho_scale = 1.15; cam.location = (0, -5, 0); cam.rotation_euler = (np.radians(90), 0, 0)
    objs = [o for o in scene.objects if o.type == 'MESH']
    os.makedirs(os.path.join(HERE, 'frames_' + SPLATS), exist_ok=True)
    for k, obj in enumerate(objs):
        for o in objs: o.hide_render = o is not obj
        obj.location = (0, 0, 0)
        for f in range(n):
            obj.rotation_euler = (0, 0, 2 * np.pi * f / n)
            scene.render.filepath = os.path.join(HERE, 'frames_' + SPLATS, f'{k * n + f:04d}.png')
            bpy.ops.render.render(write_still=True)
elif args:
    scene.render.engine = 'CYCLES'; scene.cycles.samples = 8
    scene.render.filepath = os.path.join(HERE, args[0]); bpy.ops.render.render(write_still=True)
else:
    def setup_view():
        for area in bpy.context.screen.areas:
            if area.type == 'VIEW_3D':
                area.spaces[0].shading.type = 'MATERIAL'; area.spaces[0].overlay.show_floor = False
                with bpy.context.temp_override(area=area, region=area.regions[-1]):
                    bpy.ops.view3d.view_all()
    bpy.app.timers.register(setup_view, first_interval=0.5)
