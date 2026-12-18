"""blender -b <file.blend> --python blender_preview.py -- <out_prefix> [tag]  -> front + 3/4 Workbench renders of each *_STACK"""
import bpy, sys, math, mathutils

argv = sys.argv[sys.argv.index("--") + 1:]
prefix = argv[0]
only = argv[1] if len(argv) > 1 else None
sc = bpy.context.scene
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.light = "STUDIO"
sc.display.shading.color_type = "TEXTURE"
sc.display.shading.show_cavity = True
sc.render.resolution_x, sc.render.resolution_y = 600, 760
sc.render.film_transparent = False
sc.world = sc.world or bpy.data.worlds.new("W")
dg = bpy.context.evaluated_depsgraph_get()
for ob in [o for o in sc.objects if o.name.endswith("_STACK")]:
    if only and only not in ob.name:
        continue
    ev = ob.evaluated_get(dg)
    bb = [ob.matrix_world @ mathutils.Vector(c) for c in ev.bound_box]
    lo = mathutils.Vector((min(v.x for v in bb), min(v.y for v in bb), min(v.z for v in bb)))
    hi = mathutils.Vector((max(v.x for v in bb), max(v.y for v in bb), max(v.z for v in bb)))
    ctr = (lo + hi) / 2
    size = max(hi.x - lo.x, hi.z - lo.z)
    for view, (az, el) in {"front": (0, 0), "34": (35, 12)}.items():
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        sc.collection.objects.link(cam)
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = size * 1.15
        a, e = math.radians(az), math.radians(el)
        dist = size * 3
        cam.location = ctr + mathutils.Vector((dist * math.sin(a) * math.cos(e), -dist * math.cos(a) * math.cos(e), dist * math.sin(e)))
        cam.rotation_euler = (ctr - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.camera = cam
        if prefix == "DIR":  # save next to the building's facade.json
            import os
            sc.render.filepath = os.path.join(os.path.dirname(ob["facade_json"]), f"bl_{view}.png")
        else:
            sc.render.filepath = f"{prefix}_{ob.name}_{view}.png"
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(cam)
        print("rendered", sc.render.filepath)
