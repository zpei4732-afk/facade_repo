import bpy
dg = bpy.context.evaluated_depsgraph_get()
for o in bpy.data.objects:
    if o.name.startswith("STREET_") or o.name.startswith("REBUILD_"):
        ev = o.evaluated_get(dg)
        me = ev.to_mesh()
        n = len(me.vertices)
        zs = [v.co.z for v in me.vertices]
        print(o.name, "verts", n, "zmax", round(max(zs), 2) if zs else None, "loc", tuple(round(c, 1) for c in o.location))
        ev.to_mesh_clear()
md = bpy.data.objects["STREET_00"].modifiers[0]
for it in md.node_group.interface.items_tree:
    if getattr(it, "in_out", "") == "INPUT" and it.identifier in md:
        print(it.name, md[it.identifier])
