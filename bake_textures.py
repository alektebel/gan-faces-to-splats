"""Texture the fitted ICT heads from their photos and export game-ready files.   blender -b --python bake_textures.py
For each fitted/<name>.obj (+ .json, _src.png from prep_textures.py):
  - drops ICT's helper layers (eyelashes, eye occlusion/blend, lacrimal fluid): 24,591 vertices remain
  - projects the photo onto the head through the fitted camera; where the surface faces away it falls back to the
    sampled skin or hair colour; teeth, gums and sockets get flat colours
  - bakes that into ONE atlas shared by every character (same UVs for all): fitted/<name>_tex.jpg
  - exports glb/<name>.glb (neutral head + the photo's expression as a morph target) and glb/<name>_lod.glb (decimated)
  - renders previews/textured.png (front, 3/4, profile)."""
import bpy, bmesh, glob, json, math, os, numpy as np
from mathutils import Vector
HERE = os.path.dirname(os.path.abspath(__file__))
KEEP = 24591                                   # vertices below this index are real anatomy
ATLAS_W, ATLAS_H = 2560, 1024                  # baked size; 2.5 tiles wide: face | back of head | eyes, gums, teeth
GAME_W, GAME_H, LOD_W, LOD_H, LOD_RATIO = 1280, 512, 640, 256, 0.12
CELLS = {'M_ScleraLeft': (0, 0), 'M_IrisLeft': (1, 0), 'M_ScleraRight': (0, 1), 'M_IrisRight': (1, 1),
         'M_GumsTongue': (0, 2), 'M_Teeth': (1, 2)}
FLAT = [(11248, 13294, (0.25, 0.05, 0.05)), (13294, 14062, (0.35, 0.18, 0.15)),      # mouth socket, eye sockets
        (14062, 17039, (0.75, 0.38, 0.38)), (17039, 21451, (0.92, 0.90, 0.84))]      # gums and tongue, teeth

def obj_vertices(path):
    with open(path) as f:
        return np.array([l.split()[1:4] for l in f if l.startswith('v ')], dtype=np.float64)

def rodrigues(r):
    r = np.array(r); a = np.linalg.norm(r) + 1e-8; k = r / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K

def set_uv(layer, uv):
    layer.data.foreach_set('uv', uv.astype(np.float32).ravel())

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene; scene.render.engine = 'CYCLES'; scene.cycles.samples = 1; scene.cycles.device = 'CPU'
os.makedirs(os.path.join(HERE, 'glb'), exist_ok=True)
names = sorted(os.path.basename(p)[:-8] for p in glob.glob(os.path.join(HERE, 'fitted', '*_src.png')))
shown = []
for i, name in enumerate(names):
    meta = json.load(open(os.path.join(HERE, 'fitted', name + '.json')))
    posed = obj_vertices(os.path.join(HERE, 'fitted', name + '.obj'))[:KEEP]
    neutral = obj_vertices(os.path.join(HERE, 'fitted', name + '_neutral.obj'))[:KEEP]
    bpy.ops.wm.obj_import(filepath=os.path.join(HERE, 'fitted', name + '.obj'))
    obj = bpy.context.selected_objects[0]; obj.name = name; mesh = obj.data
    bpy.context.view_layer.objects.active = obj
    bm = bmesh.new(); bm.from_mesh(mesh); bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index >= KEEP], context='VERTS'); bm.to_mesh(mesh); bm.free()
    n = len(mesh.vertices); assert n == KEEP, n
    co = np.empty(n * 3); mesh.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
    assert np.abs(co - posed).max() < 1e-3, 'vertex order changed on import'   # Blender keeps OBJ axes in the mesh data
    for p in mesh.polygons: p.use_smooth = True

    # --- per-vertex projection into the photo, and how much to trust it
    R = rodrigues(meta['rotation_axis_angle']); s = meta['scale_px_per_cm']; t = np.array(meta['translation_px'])
    cam = s * posed @ R.T + t
    proj = np.stack([cam[:, 0] / 1024, 1 + cam[:, 1] / 1024], 1)             # image y = -cam y; uv v = 1 - y/1024
    nb = np.empty(n * 3); mesh.vertices.foreach_get('normal', nb); nb = nb.reshape(-1, 3)
    facing = (nb @ R.T)[:, 2]
    weight = np.clip((facing - 0.2) / 0.4, 0, 1)
    skin, hair = np.array(meta['skin_rgb']), np.array(meta['hair_rgb'])
    y, z = neutral[:, 1], neutral[:, 2]
    step = lambda v, a, b: np.clip((v - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((v - a) / (b - a), 0, 1))
    hairness = np.maximum(step(y, 7.5, 10.0), step(-z, 0.0, 2.5) * step(y, -2.5, 0.5))[:, None]   # scalp, back of skull
    fallback = hair * hairness + skin * (1 - hairness)
    weight *= step(y, -10.5, -8.5)                                            # below the chin the photo shows clothes
    inside = (proj > 0.02).all(1) & (proj < 0.98).all(1)
    weight[~inside] = 0                                                       # never sample outside the photo
    weight[11248:] = 0
    for a, b, colour in FLAT: fallback[a:b] = colour
    weight[21451:] = 1                                                        # eyeballs: straight from the photo
    mesh.attributes.new('w', 'FLOAT', 'POINT').data.foreach_set('value', weight.astype(np.float32))
    mesh.attributes.new('fallback', 'FLOAT_COLOR', 'POINT').data.foreach_set(
        'color', np.concatenate([fallback ** 2.2, np.ones((n, 1))], 1).astype(np.float32).ravel())

    # --- UVs: "proj" (photo) and "atlas" (one shared layout for all parts)
    L = len(mesh.loops); lv = np.empty(L, np.int64); mesh.loops.foreach_get('vertex_index', lv)
    uv = np.empty(L * 2, np.float32); mesh.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2).astype(np.float64)
    mat_of_loop = np.empty(L, np.int64)
    for p in mesh.polygons: mat_of_loop[p.loop_start:p.loop_start + p.loop_total] = p.material_index
    atlas = np.stack([uv[:, 0] / 2.5, uv[:, 1]], 1)                           # face tile and back-of-head tile
    for slot, m in enumerate(mesh.materials):
        if m and m.name.split('.')[0] in CELLS:
            cx, cy = CELLS[m.name.split('.')[0]]; sel = mat_of_loop == slot
            local = uv[sel] - np.floor(uv[sel].min(0))
            atlas[sel] = np.stack([(2 + 0.25 * (cx + local[:, 0])) / 2.5, (cy + local[:, 1]) / 3], 1)
    mesh.uv_layers[0].name = 'atlas'; set_uv(mesh.uv_layers['atlas'], atlas)
    set_uv(mesh.uv_layers.new(name='proj'), proj[lv])
    mesh.uv_layers.active = mesh.uv_layers['atlas']; mesh.uv_layers['atlas'].active_render = True

    # --- bake
    src = bpy.data.images.load(os.path.join(HERE, 'fitted', name + '_src.png'))
    tex = bpy.data.images.new(name + '_tex', ATLAS_W, ATLAS_H)
    mat = bpy.data.materials.new(name + '_bake'); mat.use_nodes = True; nt = mat.node_tree; nt.nodes.clear()
    uvn = nt.nodes.new('ShaderNodeUVMap'); uvn.uv_map = 'proj'
    photo = nt.nodes.new('ShaderNodeTexImage'); photo.image = src; photo.extension = 'EXTEND'
    aw = nt.nodes.new('ShaderNodeAttribute'); aw.attribute_name = 'w'
    af = nt.nodes.new('ShaderNodeAttribute'); af.attribute_name = 'fallback'
    mix = nt.nodes.new('ShaderNodeMix'); mix.data_type = 'RGBA'
    emit = nt.nodes.new('ShaderNodeEmission'); out = nt.nodes.new('ShaderNodeOutputMaterial')
    target = nt.nodes.new('ShaderNodeTexImage'); target.image = tex
    nt.links.new(uvn.outputs['UV'], photo.inputs['Vector']); nt.links.new(aw.outputs['Fac'], mix.inputs[0])
    nt.links.new(af.outputs['Color'], mix.inputs[6]); nt.links.new(photo.outputs['Color'], mix.inputs[7])
    nt.links.new(mix.outputs[2], emit.inputs['Color']); nt.links.new(emit.outputs[0], out.inputs['Surface'])
    mesh.materials.clear(); mesh.materials.append(mat)
    nt.nodes.active = target; target.select = True
    bpy.ops.object.select_all(action='DESELECT'); obj.select_set(True)
    bpy.ops.object.bake(type='EMIT', margin=6)
    tex.filepath_raw = os.path.join(HERE, 'fitted', name + '_tex.jpg'); tex.file_format = 'JPEG'
    scene.render.image_settings.quality = 92; tex.save()

    # --- final material and shape keys: Basis = neutral identity, "expression" = as in the photo
    final = bpy.data.materials.new(name); final.use_nodes = True
    bsdf = final.node_tree.nodes['Principled BSDF']; img = final.node_tree.nodes.new('ShaderNodeTexImage'); img.image = tex
    final.node_tree.links.new(img.outputs['Color'], bsdf.inputs['Base Color']); bsdf.inputs['Roughness'].default_value = 0.6
    final.node_tree.nodes.active = img
    mesh.materials.clear(); mesh.materials.append(final); mesh.uv_layers.remove(mesh.uv_layers['proj'])
    for a in ('w', 'fallback'): mesh.attributes.remove(mesh.attributes[a])
    mesh.vertices.foreach_set('co', neutral.ravel())
    obj.shape_key_add(name='Basis'); key = obj.shape_key_add(name='expression')
    key.data.foreach_set('co', co.ravel()); key.value = 1.0

    # --- export: full head with morph target, then a decimated neutral LOD with a smaller texture
    def export(o, path):
        bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o
        bpy.ops.export_scene.gltf(filepath=path, use_selection=True, export_format='GLB', export_image_format='JPEG',
                                  export_jpeg_quality=85, export_draco_mesh_compression_enable=True, export_morph=True)
    tex.scale(GAME_W, GAME_H); export(obj, os.path.join(HERE, 'glb', name + '.glb'))
    lod = obj.copy(); lod.data = mesh.copy(); scene.collection.objects.link(lod)
    lod.shape_key_clear(); bpy.context.view_layer.objects.active = lod
    mod = lod.modifiers.new('dec', 'DECIMATE'); mod.ratio = LOD_RATIO; mod.delimit = {'UV'}
    bpy.ops.object.select_all(action='DESELECT'); lod.select_set(True); bpy.ops.object.modifier_apply(modifier='dec')
    tex.scale(LOD_W, LOD_H); export(lod, os.path.join(HERE, 'glb', name + '_lod.glb'))
    print(f'RESULT {name} full {n} verts {len(mesh.polygons)} faces | lod {len(lod.data.vertices)} verts '
          f'{sum(len(p.vertices) - 2 for p in lod.data.polygons)} tris', flush=True)
    tex.reload(); shown.append((obj, lod))

# --- preview: rows = front, 3/4, profile (full head with expression), last row = LOD
DX, DZ = 30.0, 38.0
for i, (obj, lod) in enumerate(shown):
    x = (i - (len(shown) - 1) / 2) * DX
    for row, angle in enumerate((0, 40, 90)):
        o = obj if row == 0 else obj.copy()
        if row: scene.collection.objects.link(o)
        o.location = (x, 0, -row * DZ); o.rotation_euler[2] = math.radians(angle)
    lod.location = (x, 0, -3 * DZ); lod.rotation_euler[2] = math.radians(40)
cam = bpy.data.objects.new('Cam', bpy.data.cameras.new('Cam')); scene.collection.objects.link(cam)
cam.data.type = 'ORTHO'; cam.data.ortho_scale = DX * len(shown) + 4; cam.data.clip_end = 1000
cam.location = (0, -200, -1.5 * DZ - 2); cam.rotation_euler = (math.radians(90), 0, 0); scene.camera = cam
scene.render.engine = 'BLENDER_WORKBENCH'
sh = scene.display.shading; sh.light = 'FLAT'; sh.color_type = 'TEXTURE'
scene.render.resolution_x, scene.render.resolution_y = 2400, int(2400 * (4 * DZ + 4) / (DX * len(shown) + 4))
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = os.path.join(HERE, 'previews', 'textured.png'); bpy.ops.render.render(write_still=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, 'fitted', 'heads.blend'))
