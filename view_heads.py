import bpy
def setup():
    for area in bpy.context.screen.areas:
        if area.type == 'VIEW_3D':
            sp = area.spaces[0]; sp.shading.type = 'SOLID'; sp.shading.light = 'FLAT'; sp.shading.color_type = 'TEXTURE'
            sp.overlay.show_floor = False; sp.clip_end = 2000
            with bpy.context.temp_override(area=area, region=area.regions[-1]):
                bpy.ops.view3d.view_all()
bpy.app.timers.register(setup, first_interval=0.5)
