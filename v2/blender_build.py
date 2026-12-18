"""
Build Geometry-Nodes-stackable facade modules in Blender from facade.json files (v3).

  blender -b --python blender_build.py -- <out.blend> <facade.json> [facade.json ...]

Per facade (own collection, laid out along +X):
  modules  <tag>_base / _lower / _typical / _upper / _top / _roofadd  (origin bottom-left, facade plane XZ at y=0,
           street = -Y, photo texture front-projected; element shapes rect/rounded/arch/circle/capsule)
  <tag>_STACK  GN "FacadeStack" modifier: Base -> Lower -> Typical x Repeat -> Upper -> Top -> Roof Add (toggle, setback)
Corner buildings: the side face's STACK is rotated +-90 deg and attached at the main face's left/right edge.
Face attribute "elem" (int) = element class id for later GN selection / style classification.
"""
import bpy, bmesh, sys, os, json, math

argv = sys.argv[sys.argv.index("--") + 1:]
OUT_BLEND, JSONS = argv[0], argv[1:]
CLASSES = ["wall", "storefront", "door", "shutter", "window", "arch", "grille", "slot", "frame", "block", "pilaster", "fin",
           "ledge", "balcony_wall", "planter", "canopy", "railing", "awning", "ac", "band", "pier", "panel", "fence", "gate",
           "pier_gate", "shutter_box", "shutter_rail", "recess"]
CID = {c: i for i, c in enumerate(CLASSES)}
OPENING = {"storefront", "door", "shutter", "window", "arch", "slot", "recess"}
SKIP = {"letters", "pipe", "panel"}

for c in list(bpy.data.collections):
    bpy.data.collections.remove(c)
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)


def photo_material(name, img_path):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(img_path, check_existing=True)
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.8
    return m


def outline(e, x0, z0, x1, z1, n=10):
    """Counter-clockwise outline (x, z) of the element shape."""
    s = e.get("shape", "rect")
    w, h = x1 - x0, z1 - z0
    if s == "circle":
        cx, cz, rx, rz = (x0 + x1) / 2, (z0 + z1) / 2, w / 2, h / 2
        return [(cx + rx * math.cos(t), cz + rz * math.sin(t)) for t in [2 * math.pi * i / (4 * n) for i in range(4 * n)]]
    if s == "arch":
        r = w / 2
        zc = z1 - r
        pts = [(x0, z0), (x1, z0), (x1, zc)]
        pts += [((x0 + x1) / 2 + r * math.cos(t), zc + r * math.sin(t)) for t in [math.pi * i / (2 * n) for i in range(1, 2 * n)]]
        return pts + [(x0, zc)]
    if s in ("capsule", "rounded"):
        r = min(h / 2, w / 2) if s == "capsule" else min(e.get("r", 0), h / 2, w / 2)
        if r <= 1e-3:
            return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
        pts = []
        for (cx, cz, a0) in ((x1 - r, z0 + r, -90), (x1 - r, z1 - r, 0), (x0 + r, z1 - r, 90), (x0 + r, z0 + r, 180)):
            pts += [(cx + r * math.cos(math.radians(a0 + 90 * i / n)), cz + r * math.sin(math.radians(a0 + 90 * i / n))) for i in range(n + 1)]
        return pts
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]


def build_module(name, mod, W, tex_path, coll):
    H = mod["height"]
    els = [e for e in mod["elements"] if e["cls"] in CID and e["cls"] not in SKIP]
    holes = [e for e in els if e["cls"] in OPENING and e["depth"] < 0]
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")
    attr = bm.faces.layers.int.new("elem")

    def face(pts3, cls):
        vs = [bm.verts.new(p) for p in pts3]
        try:
            f = bm.faces.new(vs)
        except ValueError:
            return None
        f[attr] = CID.get(cls, 0)
        for l in f.loops:
            x, y, z = l.vert.co
            l[uv].uv = (min(max(x / W, 0), 1), min(max(z / H, 0), 1))
        return f

    clip = lambda e: (max(0.0, e["x"]), max(0.0, e["y"]), min(W, e["x"] + e["w"]), min(H, e["y"] + e["h"]))
    # wall with rectangular holes (grid decomposition) ...
    xs = sorted(set([0.0, W] + [clip(e)[0] for e in holes] + [clip(e)[2] for e in holes]))
    zs = sorted(set([0.0, H] + [clip(e)[1] for e in holes] + [clip(e)[3] for e in holes]))
    for i in range(len(xs) - 1):
        for j in range(len(zs) - 1):
            cx, cz = (xs[i] + xs[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2
            if xs[i + 1] - xs[i] < 1e-4 or zs[j + 1] - zs[j] < 1e-4:
                continue
            if any(clip(e)[0] < cx < clip(e)[2] and clip(e)[1] < cz < clip(e)[3] for e in holes):
                continue
            face([(xs[i], 0, zs[j]), (xs[i + 1], 0, zs[j]), (xs[i + 1], 0, zs[j + 1]), (xs[i], 0, zs[j + 1])], "wall")
    # ... plus wall infill between each hole's rectangle and its real (curved) outline
    for e in holes:
        x0, z0, x1, z1 = clip(e)
        if x1 - x0 < 0.01 or z1 - z0 < 0.01 or e.get("shape", "rect") == "rect":
            continue
        P = outline(e, x0, z0, x1, z1)
        cxm, czm = (x0 + x1) / 2, (z0 + z1) / 2
        # wall infill: fan from each rectangle corner over the outline points lying in that corner's quadrant
        for (rx, rz) in ((x0, z0), (x1, z0), (x1, z1), (x0, z1)):
            sx, sz = (1 if rx > cxm else -1), (1 if rz > czm else -1)
            idx = [i for i, p in enumerate(P) if (p[0] - cxm) * sx >= -1e-6 and (p[1] - czm) * sz >= -1e-6]
            if len(idx) < 2:
                continue
            # keep outline order, handling wrap-around
            idx.sort()
            gaps = [b - a for a, b in zip(idx, idx[1:])]
            if gaps and max(gaps) > 1:
                k = gaps.index(max(gaps)) + 1
                idx = idx[k:] + idx[:k]
            arc = [P[i] for i in idx]
            for a, b in zip(arc[:-1], arc[1:]):
                if math.dist(a, (rx, rz)) > 1e-4 and math.dist(b, (rx, rz)) > 1e-4 and math.dist(a, b) > 1e-5:
                    face([(rx, 0, rz), (a[0], 0, a[1]), (b[0], 0, b[1])], "wall")
    # elements
    for e in els:
        x0, z0, x1, z1 = clip(e)
        if x1 - x0 < 0.01 or z1 - z0 < 0.01:
            continue
        d, c = e["depth"], e["cls"]
        if c in ("awning", "canopy", "ledge") and d > 0:
            z0 = max(z0, z1 - 0.15)
        P = outline(e, x0, z0, x1, z1)
        if abs(d) < 1e-3:
            face([(p[0], -0.005, p[1]) for p in P], c)   # flush material panel / relief line
            continue
        y = -d  # recess -> +Y, protrusion -> -Y
        face([(p[0], y, p[1]) for p in (P if d < 0 else P)], c)              # back (recess) or front (protrusion)
        for a, b in zip(P, P[1:] + P[:1]):                                       # reveals / sides
            face([(a[0], 0, a[1]), (b[0], 0, b[1]), (b[0], y, b[1]), (a[0], y, a[1])], c)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    ob.data.materials.append(photo_material(name + "_mat", tex_path))
    ob["module_role"] = mod["role"]; ob["height_m"] = H; ob["repeat"] = mod.get("repeat", 1)
    if mod.get("unit"):
        ob["unit_width_m"] = mod["unit"]["width"]; ob["repeat_x"] = mod["unit"]["repeat_x"]
    return ob


def join_modules(name, objs, coll):
    if not objs:
        return None, 0.0
    z = 0.0
    bm = bmesh.new()
    mats = []
    for o in objs:
        tmp = bmesh.new(); tmp.from_mesh(o.data)
        bmesh.ops.translate(tmp, verts=tmp.verts, vec=(0, 0, z))
        for f in tmp.faces:
            f.material_index = len(mats)
        me_tmp = bpy.data.meshes.new("tmp"); tmp.to_mesh(me_tmp); tmp.free()
        bm.from_mesh(me_tmp); bpy.data.meshes.remove(me_tmp)
        mats.append(o.data.materials[0])
        z += o["height_m"]
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    ob = bpy.data.objects.new(name, me); coll.objects.link(ob)
    for m in mats:
        ob.data.materials.append(m)
    ob["height_m"] = z
    for o in objs:
        bpy.data.objects.remove(o)
    return ob, z


def facade_stack_group():
    if "FacadeStack" in bpy.data.node_groups:
        return bpy.data.node_groups["FacadeStack"]
    ng = bpy.data.node_groups.new("FacadeStack", "GeometryNodeTree")
    I = ng.interface
    I.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    for nm in ("Base", "Lower", "Typical", "Upper", "Top", "Roof Add"):
        I.new_socket(nm, in_out="INPUT", socket_type="NodeSocketObject")
    s = I.new_socket("Repeat", in_out="INPUT", socket_type="NodeSocketInt"); s.default_value = 3; s.min_value = 0
    for nm in ("Base H", "Lower H", "Typical H", "Upper H", "Top H"):
        s = I.new_socket(nm, in_out="INPUT", socket_type="NodeSocketFloat"); s.default_value = 3.0
    s = I.new_socket("Use Roof Add", in_out="INPUT", socket_type="NodeSocketBool"); s.default_value = True
    s = I.new_socket("Roof Setback", in_out="INPUT", socket_type="NodeSocketFloat"); s.default_value = 0.3
    N, L = ng.nodes, ng.links
    gi = N.new("NodeGroupInput"); gi.location = (-1400, 0)
    go = N.new("NodeGroupOutput"); go.location = (900, 0)
    join = N.new("GeometryNodeJoinGeometry"); join.location = (650, 0)
    L.new(join.outputs[0], go.inputs["Geometry"])

    def math_(op, a, b, loc):
        n = N.new("ShaderNodeMath"); n.operation = op; n.location = loc
        for k, v in enumerate((a, b)):
            L.new(v, n.inputs[k])
        return n.outputs[0]

    def obj_geo(sock, loc):
        oi = N.new("GeometryNodeObjectInfo"); oi.location = loc; oi.transform_space = "ORIGINAL"
        L.new(gi.outputs[sock], oi.inputs["Object"])
        return oi.outputs["Geometry"]

    def place(geo, z, loc, y=None):
        cx = N.new("ShaderNodeCombineXYZ"); cx.location = (loc[0], loc[1] - 120)
        L.new(z, cx.inputs["Z"])
        if y is not None:
            L.new(y, cx.inputs["Y"])
        tr = N.new("GeometryNodeTransform"); tr.location = loc
        L.new(geo, tr.inputs["Geometry"]); L.new(cx.outputs[0], tr.inputs["Translation"])
        return tr.outputs[0]

    g = gi.outputs
    z_typ = math_("ADD", g["Base H"], g["Lower H"], (-1100, -300))
    z_up = math_("ADD", z_typ, math_("MULTIPLY", g["Repeat"], g["Typical H"], (-1100, -450)), (-900, -450))
    z_top = math_("ADD", z_up, g["Upper H"], (-700, -450))
    z_roof = math_("ADD", z_top, g["Top H"], (-500, -450))
    L.new(obj_geo("Base", (-300, 400)), join.inputs[0])
    L.new(place(obj_geo("Lower", (-300, 250)), g["Base H"], (0, 250)), join.inputs[0])
    ml = N.new("GeometryNodeMeshLine"); ml.location = (-300, 0); ml.mode = "OFFSET"
    L.new(g["Repeat"], ml.inputs["Count"])
    sl = N.new("ShaderNodeCombineXYZ"); sl.location = (-500, 0); L.new(z_typ, sl.inputs["Z"])
    of = N.new("ShaderNodeCombineXYZ"); of.location = (-500, -120); L.new(g["Typical H"], of.inputs["Z"])
    L.new(sl.outputs[0], ml.inputs["Start Location"]); L.new(of.outputs[0], ml.inputs["Offset"])
    iop = N.new("GeometryNodeInstanceOnPoints"); iop.location = (0, 0)
    L.new(ml.outputs[0], iop.inputs["Points"]); L.new(obj_geo("Typical", (-300, -150)), iop.inputs["Instance"])
    L.new(iop.outputs[0], join.inputs[0])
    L.new(place(obj_geo("Upper", (-300, -300)), z_up, (0, -300)), join.inputs[0])
    L.new(place(obj_geo("Top", (-300, -450)), z_top, (0, -450)), join.inputs[0])
    roof = place(obj_geo("Roof Add", (-300, -650)), z_roof, (0, -650), y=g["Roof Setback"])
    sw = N.new("GeometryNodeSwitch"); sw.location = (300, -650); sw.input_type = "GEOMETRY"
    L.new(g["Use Roof Add"], sw.inputs[0]); L.new(roof, sw.inputs[2])
    L.new(sw.outputs[0], join.inputs[0])
    return ng


root = bpy.context.scene.collection
lib = bpy.data.collections.new("FACADES"); root.children.link(lib)
ng = facade_stack_group()
facs = [(jp, json.load(open(jp, encoding="utf-8"))) for jp in JSONS]
facs.sort(key=lambda t: (t[1].get("corner") is not None, t[1]["photo"], t[1]["id"]))  # main faces first
built = {}
x_off = 0.0
for jp, fac in facs:
    d = os.path.dirname(jp)
    tag = f'{fac["photo"].replace(" ", "").replace("-", "")}_{fac["id"]}'
    bc = bpy.data.collections.new(tag); lib.children.link(bc)
    mc = bpy.data.collections.new(tag + "_modules"); bc.children.link(mc)
    W = fac["facade_width"]
    stack = fac["stack"]
    ti = next((i for i, m in enumerate(stack) if m["role"] == "typical"), None)
    objs, lower, upper = {}, [], []
    for i, m in enumerate(stack):
        ob = build_module(f"{tag}_{m['role']}_{i}", m, W, os.path.join(d, m["texture"]), mc)
        r = m["role"]
        if r in ("base", "fence") and "Base" not in objs:
            objs["Base"] = ob
        elif r == "typical":
            objs["Typical"] = ob
        elif r == "top":
            objs["Top"] = ob
        elif ti is not None and i > ti:
            upper.append(ob)
        else:
            lower.append(ob)
    lo, loH = join_modules(f"{tag}_lower", lower, mc)
    up, upH = join_modules(f"{tag}_upper", upper, mc)
    if lo: objs["Lower"] = lo
    if up: objs["Upper"] = up
    if fac.get("roof_add"):
        objs["Roof Add"] = build_module(f"{tag}_roofadd", fac["roof_add"], W, os.path.join(d, fac["roof_add"]["texture"]), mc)
    for k, ob in enumerate(objs.values()):
        ob.location = (x_off + k * (W + 1.0), 8.0, -40.0)
    stk = bpy.data.objects.new(tag + "_STACK", bpy.data.meshes.new(tag + "_STACK"))
    bc.objects.link(stk)
    mod = stk.modifiers.new("FacadeStack", "NODES"); mod.node_group = ng
    ident = {it.name: it.identifier for it in ng.interface.items_tree if getattr(it, "in_out", None) == "INPUT"}
    for k in ("Base", "Lower", "Typical", "Upper", "Top", "Roof Add"):
        if k in objs:
            mod[ident[k]] = objs[k]
    Hr = lambda r: next((m["height"] for m in stack if m["role"] == r), 0.0)
    mod[ident["Repeat"]] = stack[ti]["repeat"] if ti is not None else 0
    mod[ident["Base H"]] = next((m["height"] for m in stack if m["role"] in ("base", "fence")), 0.0)
    mod[ident["Typical H"]] = Hr("typical")
    mod[ident["Top H"]] = Hr("top")
    mod[ident["Lower H"]] = loH
    mod[ident["Upper H"]] = upH
    mod[ident["Use Roof Add"]] = bool(fac.get("roof_add"))
    mod[ident["Roof Setback"]] = fac["roof_add"]["setback_m"] if fac.get("roof_add") else 0.3
    stk["facade_json"] = jp
    c = fac.get("corner")
    if c and (fac["photo"], c["main"]) in built:
        mstk, mW = built[(fac["photo"], c["main"])]
        if c["side"] == "left":   # side face ends at the main face's left edge, runs back along +Y
            stk.location = (mstk.location.x, W, 0); stk.rotation_euler = (0, 0, -math.pi / 2)
        else:                      # starts at the main face's right edge
            stk.location = (mstk.location.x + mW, 0, 0); stk.rotation_euler = (0, 0, math.pi / 2)
        stk["corner_of"] = mstk.name
    else:
        stk.location = (x_off, 0, 0)
        x_off += W + 4.0 + max([f2["facade_width"] for _, f2 in facs if f2.get("corner") and f2["photo"] == fac["photo"]
                               and f2["corner"]["main"] == fac["id"]] + [0])
    built[(fac["photo"], fac["id"])] = (stk, W)
    print("built", tag, list(objs.keys()), "corner" if c else "", flush=True)

bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND, relative_remap=True)
print("saved", OUT_BLEND)
