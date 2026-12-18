"""
Blender 4.5 (headless):  blender -b --python gn_build.py -- <out.blend> [street_seed]

1. module library: every building module (B / M / T / A) becomes a mesh object in collection LIB_<role>
   (wall with holes on the structural grid, reveals, glass/infill, D-level relief boxes, fixtures), with
   material SLOTS only (wall_B, wall_M, trim, glass ...). Colours come from the plot object's custom
   properties (material scheme), read in the shader through an Object Attribute node.
2. node group FacadeStack: B + (M1 [+ M2]) x n + T + A from the four collections, by index or by seed
   (random mode: n in [1, max_floors], every role picked at random), width parameter rescales modules.
3. objects REBUILD_<building>: the original building re-assembled from its own modules (validation).
4. objects STREET_<k>: a random street (GN random mode, seed per plot, scheme and width from library stats).
5. ray-cast grid of every REBUILD object -> out/<photo>/<id>/gn_grid.npz (depth + material slot) for score4.py.
6. renders: out/<photo>/<id>/gn_front.png, v4/street.png
"""
import bpy, bmesh, sys, os, json, math, random
import numpy as np
from mathutils import Vector

ARGV = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
HERE = os.path.dirname(os.path.abspath(__file__))
V5 = os.environ.get("FACADE_V5") == "1"
DATA5 = os.path.join(os.path.dirname(HERE), "v5", "data")
OUT4 = os.path.join(os.path.dirname(HERE), "v5", "out") if V5 else os.path.join(HERE, "out")
RUNDIR = os.path.dirname(OUT4)
BLEND = ARGV[0] if ARGV else os.path.join(RUNDIR, "facades_v5.blend" if V5 else "facades_v4.blend")
SEED = int(ARGV[1]) if len(ARGV) > 1 else 7
LIB = json.load(open(os.path.join(RUNDIR, "library.json"), encoding="utf-8"))
SLOTS = ["wall_B", "wall_M", "wall_T", "wall_A", "trim", "frame", "glass", "metal", "shutter", "awning", "sign", "ac"]
SI = {s: i for i, s in enumerate(SLOTS)}


def jload(p):
    return json.load(open(p, encoding="utf-8"))


def hex_rgba(h):
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5)) + (1.0,)


def srgb_to_lin(c):
    return tuple((x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4) if i < 3 else x for i, x in enumerate(c))


# ------------------------------------------------------------------ scene reset
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
for c in list(bpy.data.collections):
    bpy.data.collections.remove(c)
for m in list(bpy.data.meshes):
    bpy.data.meshes.remove(m)
for ng in list(bpy.data.node_groups):
    bpy.data.node_groups.remove(ng)
scene = bpy.context.scene


def coll(name, parent=None, hide=False):
    c = bpy.data.collections.new(name)
    (parent or scene.collection).children.link(c)
    if hide:
        c.hide_render = True
        c.hide_viewport = True
    return c


# ------------------------------------------------------------------ materials (slot -> object attribute colour)
MATS = {}
for s in SLOTS:
    m = bpy.data.materials.get("v4_" + s) or bpy.data.materials.new("v4_" + s)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    at = nt.nodes.new("ShaderNodeAttribute"); at.attribute_type = "OBJECT"; at.attribute_name = s
    nt.links.new(at.outputs["Color"], bs.inputs["Base Color"])
    bs.inputs["Roughness"].default_value = 0.15 if s == "glass" else (0.45 if s in ("metal", "frame") else 0.8)
    if s in ("metal", "frame"):
        bs.inputs["Metallic"].default_value = 0.6
    nt.links.new(bs.outputs[0], out.inputs[0])
    m.diffuse_color = (0.7, 0.7, 0.7, 1)
    MATS[s] = m


def tex_material(name, path):
    m = bpy.data.materials.new("tex_" + name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bs = nt.nodes.new("ShaderNodeBsdfPrincipled")
    im = nt.nodes.new("ShaderNodeTexImage")
    im.image = bpy.data.images.load(path, check_existing=True)
    im.extension = "EXTEND"
    uvn = nt.nodes.new("ShaderNodeUVMap"); uvn.uv_map = "UVMap"
    nt.links.new(uvn.outputs[0], im.inputs["Vector"])
    nt.links.new(im.outputs["Color"], bs.inputs["Base Color"])
    bs.inputs["Roughness"].default_value = 0.75
    nt.links.new(bs.outputs[0], out.inputs[0])
    return m


# ------------------------------------------------------------------ module mesh builder
class MB:
    def __init__(self):
        self.bm = bmesh.new()

    def poly(self, pts, slot):
        vs = [self.bm.verts.new(p) for p in pts]
        try:
            f = self.bm.faces.new(vs)
            f.material_index = SI[slot]
        except ValueError:
            pass

    def quad_front(self, x0, z0, x1, z1, y, slot):          # facing -Y (street)
        self.poly([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], slot)

    def box(self, x0, z0, x1, z1, y0, y1, slot, front=True, back=False):
        """axis box between y0 < y1 (street side = y0)"""
        if front:
            self.quad_front(x0, z0, x1, z1, y0, slot)
        if back:
            self.poly([(x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)], slot)
        self.poly([(x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)], slot)   # left
        self.poly([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], slot)   # right
        self.poly([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], slot)   # top
        self.poly([(x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)], slot)   # bottom

    def box_unwrap(self, w, h):
        """Box unwrap that follows the geometry (user 2026-12-01): every face is projected along its own dominant
        axis at the same metres-per-texel as the photo. Front / glass faces map 1:1 onto the module photo; the side
        and top faces of reliefs and reveals are unfolded about their street-side edge, so they continue the colour
        that touches that edge (a slab's side shows the slab edge, a window reveal shows the wall around it)."""
        bm = self.bm
        bm.normal_update()
        uv = bm.loops.layers.uv.new("UVMap")
        for f in bm.faces:
            n = f.normal
            yf = min(v.co.y for v in f.verts)
            behind = max(v.co.y for v in f.verts) > 1e-3        # reveal / recess (behind the wall plane)
            ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
            for l in f.loops:
                c = l.vert.co
                dlt = c.y - yf
                if ay >= ax and ay >= az:
                    u, v = c.x, c.z
                elif ax >= az:
                    s = math.copysign(1.0, n.x)
                    u, v = (c.x + s * dlt if behind else c.x - s * dlt), c.z
                else:
                    s = math.copysign(1.0, n.z)
                    u, v = c.x, (c.z + s * dlt if behind else c.z - s * dlt)
                l[uv].uv = (u / max(w, 1e-6), v / max(h, 1e-6))

    def finish(self, name, w, h, tex=None):
        me = bpy.data.meshes.new(name)
        bmesh.ops.remove_doubles(self.bm, verts=self.bm.verts, dist=1e-5)
        self.box_unwrap(w, h)
        if tex:
            for f in self.bm.faces:
                f.material_index = len(SLOTS)          # the module's own photo material
        self.bm.to_mesh(me)
        self.bm.free()
        for s in SLOTS:
            me.materials.append(MATS[s])
        if tex:
            me.materials.append(tex_material(name, tex))
        a = me.attributes.new("mod_h", "FLOAT", "POINT"); a.data.foreach_set("value", [h] * len(me.vertices))
        b = me.attributes.new("mod_w", "FLOAT", "POINT"); b.data.foreach_set("value", [w] * len(me.vertices))
        return me


def arch_pts(x, z, w, h, n=12, y=0.0):
    r = w / 2
    zc = z + h - r
    return [(x + r - r * math.cos(math.pi * k / n), y, zc + r * math.sin(math.pi * k / n)) for k in range(n + 1)]


def build_module(name, m, role, tex=None):
    wall = {"B": "wall_B", "M": "wall_M", "T": "wall_T", "A": "wall_A"}[role]
    mb = MB()
    W, H = m["w"], m["h"]
    uw = m["unit_w"]
    nb = m["bays"]
    bx0 = m.get("bay_x0") or [b * uw for b in range(nb)]
    # wall strip of each bay: between the midpoints of neighbouring bays (bays are not exactly W/n apart)
    bounds = [0.0] + [(bx0[b - 1] + uw + bx0[b]) / 2 for b in range(1, nb)] + [W]
    for b in range(nb):
        ox = bx0[b]
        lo, hi = bounds[b], bounds[b + 1]
        holes = [(ox + o["x"], o["y"], ox + o["x"] + o["w"], o["y"] + o["h"]) for o in m["openings"]] + \
                [(ox + e["x"], e["y"], ox + e["x"] + e["w"], e["y"] + e["h"]) for e in m["relief"] if e["depth"] < -0.06]
        xs = sorted({lo, hi} | {v for hb in holes for v in (hb[0], hb[2])})
        zs = sorted({0.0, H} | {v for hb in holes for v in (hb[1], hb[3])})
        xs = [x for x in xs if lo - 1e-6 <= x <= hi + 1e-6]
        zs = [z for z in zs if -1e-6 <= z <= H + 1e-6]
        for i in range(len(xs) - 1):
            for j in range(len(zs) - 1):
                cx, cz = (xs[i] + xs[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2
                if any(h0 < cx < h2 and h1 < cz < h3 for h0, h1, h2, h3 in holes):
                    continue
                mb.quad_front(xs[i], zs[j], xs[i + 1], zs[j + 1], 0.0, wall)
        # openings: reveal, frame, glass / infill
        for o in m["openings"]:
            x0, z0, x1, z1 = ox + o["x"], o["y"], ox + o["x"] + o["w"], o["y"] + o["h"]
            d = max(0.05, -o["depth"])
            infill = {"I_shutter": "shutter", "I_door": "frame", "I_storefront": "glass"}.get(o["infill"], "glass")
            if o["shape"] == "arch":
                pts = arch_pts(x0, z0, o["w"], o["h"])
                zs_ = z1 - o["w"] / 2
                # spandrels (wall) between the rectangle hole and the round head
                mb.poly([(x0, 0, zs_)] + pts[:len(pts) // 2 + 1][1:] + [(x0, 0, z1)], wall)
                mb.poly([pts[len(pts) // 2]] + pts[len(pts) // 2 + 1:] + [(x1, 0, z1)], wall)
                glass = [(x0, d, z0), (x1, d, z0)] + [(p[0], d, p[2]) for p in reversed(pts)]
                mb.poly(glass, infill)
                prev = (x0, z0)
                ring = [(x0, z0)] + [(p[0], p[2]) for p in pts] + [(x1, z0)]
                for k in range(len(ring) - 1):
                    a, c = ring[k], ring[k + 1]
                    mb.poly([(a[0], 0, a[1]), (c[0], 0, c[1]), (c[0], d, c[1]), (a[0], d, a[1])], wall)
            else:
                mb.box(x0, z0, x1, z1, 0.0, d, wall, front=False)
                mb.quad_front(x0, z0, x1, z1, d, infill)
                if infill == "glass":
                    f = 0.05
                    for a0, b0, a1, b1 in ((x0, z0, x1, z0 + f), (x0, z1 - f, x1, z1), (x0, z0, x0 + f, z1), (x1 - f, z0, x1, z1)):
                        mb.box(a0, b0, a1, b1, d - 0.03, d, "frame", back=False)
                    if o["w"] > 0.9 and o["infill"] != "I_door":
                        mb.box((x0 + x1) / 2 - 0.025, z0, (x0 + x1) / 2 + 0.025, z1, d - 0.03, d, "frame")
            if o.get("surround"):
                g = 0.08
                for a0, b0, a1, b1 in ((x0 - g, z0 - g, x1 + g, z0), (x0 - g, z1, x1 + g, z1 + g), (x0 - g, z0, x0, z1), (x1, z0, x1 + g, z1)):
                    mb.box(a0, b0, a1, b1, -0.08, 0.0, "trim")
        # relief
        for e in m["relief"]:
            x0, z0, x1, z1 = ox + e["x"], e["y"], ox + e["x"] + e["w"], e["y"] + e["h"]
            if e["depth"] > 0.06:
                mb.box(x0, z0, x1, z1, -e["depth"], 0.0, "trim" if e["D"] == "D+1" else wall)
            elif e["depth"] < -0.06:
                d = -e["depth"]
                mb.box(x0, z0, x1, z1, 0.0, d, wall, front=False)
                mb.quad_front(x0, z0, x1, z1, d, wall)
        # fixtures (grilles, AC, signs, awnings, pipes, railings): not the building body -> not modelled
    return mb.finish(name, W, H, tex)


# ------------------------------------------------------------------ library collections
ROOT_LIB = coll("LIBRARY", hide=True)
LIBC = {r: coll("LIB_" + r, ROOT_LIB) for r in "BMTA"}
# v5: modules failing the sanity checks live in LIBX_<role>: used to rebuild their own building, never by random streets
LIBX = {r: coll("LIBX_" + r, ROOT_LIB) for r in "BMTA"}
INDEX = {r: [] for r in "BMTA"}        # role -> [(type_id, building, module)]
XINDEX = {r: [] for r in "BMTA"}
for t in LIB["types"]:
    for mem in t["members"]:
        (XINDEX if t.get("excluded") else INDEX)[t["role"]].append((t["id"], mem["building"], mem["module"]))
BJ = {k: jload(os.path.join(OUT4, *k.split("/"), "building.json")) for k in LIB["buildings"]}
for r in "BMTA":
    for target, IDX in ((LIBC[r], INDEX[r]), (LIBX[r], XINDEX[r])):
        for i, (tid, bk, mn) in enumerate(IDX):
            m = BJ[bk]["modules"][mn]
            nm = f"{i:03d}_{tid}__{bk.replace('/', '_')}_{mn}"
            tj = os.path.join(OUT4, *bk.split("/"), "textures.json")
            tinfo = jload(tj).get(mn, {}) if os.path.exists(tj) else {}
            tex = os.path.join(OUT4, *bk.split("/"), tinfo["file"]) if tinfo.get("file") else None
            me = build_module(nm, m, r, tex)
            ob = bpy.data.objects.new(nm, me)
            target.objects.link(ob)
            ob["type"], ob["building"], ob["module"] = tid, bk, mn


def idx_of(role, bk, mn):
    for i, (tid, b, m) in enumerate(INDEX[role]):
        if b == bk and m == mn:
            return i
    return -1


def xidx_of(role, bk, mn):
    for i, (tid, b, m) in enumerate(XINDEX[role]):
        if b == bk and m == mn:
            return i
    return -1


# ------------------------------------------------------------------ node groups
def sock(node, name, out=False):
    socks = node.outputs if out else node.inputs
    for s in socks:
        if s.name == name and s.enabled:
            return s
    raise KeyError(f"{node.bl_idname}.{name}")


def pick_group():
    ng = bpy.data.node_groups.new("PickModule", "GeometryNodeTree")
    I = ng.interface
    I.new_socket("Collection", in_out="INPUT", socket_type="NodeSocketCollection")
    I.new_socket("Index", in_out="INPUT", socket_type="NodeSocketInt")
    I.new_socket("Width", in_out="INPUT", socket_type="NodeSocketFloat")
    I.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    I.new_socket("Height", in_out="OUTPUT", socket_type="NodeSocketFloat")
    N, L = ng.nodes, ng.links
    gi = N.new("NodeGroupInput"); go = N.new("NodeGroupOutput")
    ci = N.new("GeometryNodeCollectionInfo"); ci.transform_space = "ORIGINAL"
    sock(ci, "Separate Children").default_value = True
    sock(ci, "Reset Children").default_value = True
    L.new(gi.outputs["Collection"], sock(ci, "Collection"))
    idx = N.new("GeometryNodeInputIndex")
    cmp = N.new("FunctionNodeCompare"); cmp.data_type = "INT"; cmp.operation = "NOT_EQUAL"
    L.new(idx.outputs[0], sock(cmp, "A")); L.new(gi.outputs["Index"], sock(cmp, "B"))
    dg = N.new("GeometryNodeDeleteGeometry"); dg.domain = "INSTANCE"
    L.new(sock(ci, "Instances", True), sock(dg, "Geometry")); L.new(sock(cmp, "Result", True), sock(dg, "Selection"))
    rl = N.new("GeometryNodeRealizeInstances")
    L.new(sock(dg, "Geometry", True), sock(rl, "Geometry"))
    stats = {}
    for an in ("mod_h", "mod_w"):
        na = N.new("GeometryNodeInputNamedAttribute"); na.data_type = "FLOAT"; sock(na, "Name").default_value = an
        st = N.new("GeometryNodeAttributeStatistic"); st.data_type = "FLOAT"; st.domain = "POINT"
        L.new(sock(rl, "Geometry", True), sock(st, "Geometry")); L.new(sock(na, "Attribute", True), sock(st, "Attribute"))
        stats[an] = st
    # scale x = Width / mod_w when Width > 0
    div = N.new("ShaderNodeMath"); div.operation = "DIVIDE"
    L.new(gi.outputs["Width"], div.inputs[0]); L.new(sock(stats["mod_w"], "Max", True), div.inputs[1])
    gt = N.new("FunctionNodeCompare"); gt.data_type = "FLOAT"; gt.operation = "GREATER_THAN"
    L.new(gi.outputs["Width"], sock(gt, "A")); sock(gt, "B").default_value = 0.01
    sw = N.new("GeometryNodeSwitch"); sw.input_type = "FLOAT"
    L.new(sock(gt, "Result", True), sock(sw, "Switch")); sock(sw, "False").default_value = 1.0; L.new(div.outputs[0], sock(sw, "True"))
    cxyz = N.new("ShaderNodeCombineXYZ"); cxyz.inputs[1].default_value = 1; cxyz.inputs[2].default_value = 1
    L.new(sock(sw, "Output", True), cxyz.inputs[0])
    tr = N.new("GeometryNodeTransform")
    L.new(sock(rl, "Geometry", True), sock(tr, "Geometry")); L.new(cxyz.outputs[0], sock(tr, "Scale"))
    # index < 0 -> nothing
    ge = N.new("FunctionNodeCompare"); ge.data_type = "INT"; ge.operation = "GREATER_EQUAL"
    L.new(gi.outputs["Index"], sock(ge, "A")); sock(ge, "B").default_value = 0
    sg = N.new("GeometryNodeSwitch"); sg.input_type = "GEOMETRY"
    L.new(sock(ge, "Result", True), sock(sg, "Switch")); L.new(sock(tr, "Geometry", True), sock(sg, "True"))
    sh = N.new("GeometryNodeSwitch"); sh.input_type = "FLOAT"
    L.new(sock(ge, "Result", True), sock(sh, "Switch")); L.new(sock(stats["mod_h"], "Max", True), sock(sh, "True"))
    L.new(sock(sg, "Output", True), go.inputs["Geometry"]); L.new(sock(sh, "Output", True), go.inputs["Height"])
    return ng


def stack_group(pick):
    ng = bpy.data.node_groups.new("FacadeStack", "GeometryNodeTree")
    I = ng.interface
    I.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for r in "BMTA":
        s = I.new_socket(f"{r} Library", in_out="INPUT", socket_type="NodeSocketCollection")
        s.default_value = LIBC[r]
    for nm, typ, dv in (("B index", "NodeSocketInt", -1), ("M1 index", "NodeSocketInt", 0), ("M2 index", "NodeSocketInt", -1),
                        ("M3 index", "NodeSocketInt", -1), ("M4 index", "NodeSocketInt", -1), ("Group size", "NodeSocketInt", 1),
                        ("Floors n", "NodeSocketInt", 1), ("T index", "NodeSocketInt", -1), ("A index", "NodeSocketInt", -1),
                        ("Width", "NodeSocketFloat", 0.0), ("Random", "NodeSocketBool", False), ("Seed", "NodeSocketInt", 0),
                        ("Max floors", "NodeSocketInt", 6), ("p A", "NodeSocketFloat", 0.4), ("p T", "NodeSocketFloat", 0.7)):
        s = I.new_socket(nm, in_out="INPUT", socket_type=typ)
        s.default_value = dv
    I.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi = N.new("NodeGroupInput"); go = N.new("NodeGroupOutput")
    const0 = N.new("FunctionNodeInputInt"); const0.integer = 0   # ID must be a value, not the implicit Index field

    def rnd_int(lo_sock_or_val, hi_sock, seed_off):
        """random int in [lo, hi] from Seed + offset"""
        rv = N.new("FunctionNodeRandomValue"); rv.data_type = "INT"
        L.new(const0.outputs[0], sock(rv, "ID"))
        if isinstance(lo_sock_or_val, int):
            sock(rv, "Min").default_value = lo_sock_or_val
        else:
            L.new(lo_sock_or_val, sock(rv, "Min"))
        L.new(hi_sock, sock(rv, "Max"))
        add = N.new("ShaderNodeMath"); add.operation = "ADD"; add.inputs[1].default_value = seed_off
        L.new(gi.outputs["Seed"], add.inputs[0]); L.new(add.outputs[0], sock(rv, "Seed"))
        return sock(rv, "Value", True)

    def rnd_bool(p_sock, seed_off):
        rv = N.new("FunctionNodeRandomValue"); rv.data_type = "BOOLEAN"
        L.new(const0.outputs[0], sock(rv, "ID"))
        L.new(p_sock, sock(rv, "Probability"))
        add = N.new("ShaderNodeMath"); add.operation = "ADD"; add.inputs[1].default_value = seed_off
        L.new(gi.outputs["Seed"], add.inputs[0]); L.new(add.outputs[0], sock(rv, "Seed"))
        return sock(rv, "Value", True)

    def count_minus1(r):
        ci = N.new("GeometryNodeCollectionInfo"); ci.transform_space = "ORIGINAL"
        sock(ci, "Separate Children").default_value = True
        L.new(gi.outputs[f"{r} Library"], sock(ci, "Collection"))
        ds = N.new("GeometryNodeAttributeDomainSize"); ds.component = "INSTANCES"
        L.new(sock(ci, "Instances", True), sock(ds, "Geometry"))
        sub = N.new("ShaderNodeMath"); sub.operation = "SUBTRACT"; sub.inputs[1].default_value = 1
        L.new(sock(ds, "Instance Count", True), sub.inputs[0])
        return sub.outputs[0]

    def choose(name, rnd_sock):
        sw = N.new("GeometryNodeSwitch"); sw.input_type = "INT"
        L.new(gi.outputs["Random"], sock(sw, "Switch")); L.new(gi.outputs[name], sock(sw, "False")); L.new(rnd_sock, sock(sw, "True"))
        return sock(sw, "Output", True)

    def optional(idx_sock, p_sock, seed_off):
        """random mode: present with probability p, else -1"""
        b = rnd_bool(p_sock, seed_off)
        sw = N.new("GeometryNodeSwitch"); sw.input_type = "INT"
        L.new(b, sock(sw, "Switch")); sock(sw, "False").default_value = -1; L.new(idx_sock, sock(sw, "True"))
        return sock(sw, "Output", True)

    b_idx = choose("B index", rnd_int(0, count_minus1("B"), 11))
    m1_idx = choose("M1 index", rnd_int(0, count_minus1("M"), 23))
    m2r = N.new("GeometryNodeSwitch"); m2r.input_type = "INT"   # random mode: single-floor groups
    m2_idx = choose("M2 index", sock(m2r, "Output", True)); sock(m2r, "False").default_value = -1; sock(m2r, "True").default_value = -1
    n_idx = choose("Floors n", rnd_int(1, gi.outputs["Max floors"], 37))
    t_idx = choose("T index", optional(rnd_int(0, count_minus1("T"), 41), gi.outputs["p T"], 43))
    a_idx = choose("A index", optional(rnd_int(0, count_minus1("A"), 53), gi.outputs["p A"], 59))

    def pick_node(r, idx_sock):
        g = N.new("GeometryNodeGroup"); g.node_tree = pick
        L.new(gi.outputs[f"{r} Library"], g.inputs["Collection"]); L.new(idx_sock, g.inputs["Index"])
        L.new(gi.outputs["Width"], g.inputs["Width"])
        return g

    pb = pick_node("B", b_idx)
    # repeat zone: M floors
    rin = N.new("GeometryNodeRepeatInput"); rout = N.new("GeometryNodeRepeatOutput")
    rin.pair_with_output(rout)
    rout.repeat_items.new("FLOAT", "z")
    rout.repeat_items.new("INT", "i")
    L.new(n_idx, rin.inputs["Iterations"])
    L.new(pb.outputs["Geometry"], rin.inputs["Geometry"])
    L.new(pb.outputs["Height"], rin.inputs["z"])
    # floor i uses M[(i mod k) + 1]  (k = group size: M1 alone, M1/M2 alternating, up to 4 floor types)
    gsz = choose("Group size", sock(m2r, "Output", True))     # random mode: k = 1 (m2r outputs -1 -> clamped)
    kmax = N.new("ShaderNodeMath"); kmax.operation = "MAXIMUM"; kmax.inputs[1].default_value = 1
    L.new(gsz, kmax.inputs[0])
    modk = N.new("ShaderNodeMath"); modk.operation = "FLOORED_MODULO"
    L.new(rin.outputs["i"], modk.inputs[0]); L.new(kmax.outputs[0], modk.inputs[1])
    isw = N.new("GeometryNodeIndexSwitch"); isw.data_type = "INT"
    while len(isw.index_switch_items) < 4:
        isw.index_switch_items.new()
    L.new(modk.outputs[0], isw.inputs["Index"])
    m3_idx = choose("M3 index", sock(m2r, "Output", True)); m4_idx = choose("M4 index", sock(m2r, "Output", True))
    for j, s_ in enumerate((m1_idx, m2_idx, m3_idx, m4_idx)):
        L.new(s_, isw.inputs[j + 1])
    sel_out = isw.outputs[0]
    pm = pick_node("M", sel_out)
    cz = N.new("ShaderNodeCombineXYZ"); L.new(rin.outputs["z"], cz.inputs[2])
    tm = N.new("GeometryNodeTransform"); L.new(pm.outputs["Geometry"], sock(tm, "Geometry")); L.new(cz.outputs[0], sock(tm, "Translation"))
    jn = N.new("GeometryNodeJoinGeometry")
    L.new(rin.outputs["Geometry"], jn.inputs[0]); L.new(sock(tm, "Geometry", True), jn.inputs[0])
    zadd = N.new("ShaderNodeMath"); zadd.operation = "ADD"
    L.new(rin.outputs["z"], zadd.inputs[0]); L.new(pm.outputs["Height"], zadd.inputs[1])
    iadd = N.new("ShaderNodeMath"); iadd.operation = "ADD"; iadd.inputs[1].default_value = 1
    L.new(rin.outputs["i"], iadd.inputs[0])
    L.new(jn.outputs[0], rout.inputs["Geometry"]); L.new(zadd.outputs[0], rout.inputs["z"]); L.new(iadd.outputs[0], rout.inputs["i"])
    # T then A on top
    pt = pick_node("T", t_idx)
    czt = N.new("ShaderNodeCombineXYZ"); L.new(rout.outputs["z"], czt.inputs[2])
    tt = N.new("GeometryNodeTransform"); L.new(pt.outputs["Geometry"], sock(tt, "Geometry")); L.new(czt.outputs[0], sock(tt, "Translation"))
    za = N.new("ShaderNodeMath"); za.operation = "ADD"
    L.new(rout.outputs["z"], za.inputs[0]); L.new(pt.outputs["Height"], za.inputs[1])
    pa = pick_node("A", a_idx)
    cza = N.new("ShaderNodeCombineXYZ"); L.new(za.outputs[0], cza.inputs[2])
    ta = N.new("GeometryNodeTransform"); L.new(pa.outputs["Geometry"], sock(ta, "Geometry")); L.new(cza.outputs[0], sock(ta, "Translation"))
    jall = N.new("GeometryNodeJoinGeometry")
    for s in (rout.outputs["Geometry"], sock(tt, "Geometry", True), sock(ta, "Geometry", True)):
        L.new(s, jall.inputs[0])
    L.new(jall.outputs[0], go.inputs["Geometry"])
    return ng


PICK = pick_group()
STACK = stack_group(PICK)


def set_inputs(mod, **kw):
    ids = {it.name: it.identifier for it in STACK.interface.items_tree if getattr(it, "in_out", "") == "INPUT"}
    for k, v in kw.items():
        mod[ids[k]] = v


def plot_object(name, collection, scheme, **inputs):
    me = bpy.data.meshes.new(name)
    ob = bpy.data.objects.new(name, me)
    collection.objects.link(ob)
    for s in SLOTS:
        ob[s] = srgb_to_lin(hex_rgba(scheme.get(s, "#b0b0b0")))
    md = ob.modifiers.new("FacadeStack", "NODES")
    md.node_group = STACK
    set_inputs(md, **inputs)
    return ob


def stack_kw(bk, B):
    """original rebuild: B + M group x n_draw (unclear floors drawn as the clear module) + T + A.
    More than 4 different floor types (no repetition found): the clearest floor module is stacked for every floor."""
    st = {"M": {"state": "absent"}, **{e["role"]: e for e in B["stack"]}}
    grp = list(st["M"].get("group", [])) if st["M"]["state"] == "present" else []
    nd = st["M"].get("n_draw", st["M"].get("n", 0))
    floors = nd * len(grp)
    if len(grp) > 4:
        tj = os.path.join(OUT4, *bk.split("/"), "textures.json")
        ti = jload(tj) if os.path.exists(tj) else {}
        grp = [min(grp, key=lambda g: ti.get(g, {}).get("covered_before", 1.0))]
    kw = {}

    def pick(role, mn, present=True):
        if not present:
            return -1
        i = idx_of(role, bk, mn)
        if i < 0 and xidx_of(role, bk, mn) >= 0:      # excluded module: its own LIBX collection
            kw[f"{role} Library"] = LIBX[role]
            return xidx_of(role, bk, mn)
        return i
    ids = [pick("M", g) for g in grp] + [-1] * 4
    kw.update({"B index": pick("B", "B", st["B"]["state"] == "present"),
               "M1 index": ids[0], "M2 index": ids[1], "M3 index": ids[2], "M4 index": ids[3],
               "Group size": max(1, len(grp)), "Floors n": floors if grp else 0,
               "T index": pick("T", "T", st["T"]["state"] == "present"),
               "A index": pick("A", "A", st["A"]["state"] == "present")})
    return kw


def z_bands(bk, B):
    """[(z0, z1, role)] of the rebuilt stack (same order and heights as FacadeStack)"""
    kw = stack_kw(bk, B)
    out, z = [], 0.0
    mods = B["modules"]
    if kw["B index"] >= 0:
        out.append((0.0, mods["B"]["h"], "B")); z = mods["B"]["h"]
    st = {e["role"]: e for e in B["stack"]}
    grp = list(st.get("M", {}).get("group", []))
    if len(grp) > 4:
        grp = [g for g in grp if idx_of("M", bk, g) == kw["M1 index"]][:1]
    for i in range(kw["Floors n"]):
        g = grp[i % max(1, len(grp))] if grp else None
        if g and g in mods:
            out.append((z, z + mods[g]["h"], "M")); z += mods[g]["h"]
    if kw["T index"] >= 0:
        out.append((z, z + mods["T"]["h"], "T")); z += mods["T"]["h"]
    return out


def corner_piece(name, bands, ctype, r, slots, collection):
    """v5 note 6: chamfer / curved corner = one corner module per floor band, same heights as the faces"""
    mb = MB()
    n = 10 if ctype == "curved" else 1
    for z0, z1, role in bands:
        wall = {"B": "wall_B", "M": "wall_M", "T": "wall_T"}[role]
        for k in range(n):
            a0, a1 = (math.pi / 2) * k / n, (math.pi / 2) * (k + 1) / n
            # quarter turn from the main face's left edge (x=0, y=0) to the side face (x=-r, y=r)
            # arc centre (0, r): from (0, 0) on the main face to (-r, r) where the side face starts
            p0 = (-r * math.sin(a0), r - r * math.cos(a0)) if ctype == "curved" else (0.0, 0.0)
            p1 = (-r * math.sin(a1), r - r * math.cos(a1)) if ctype == "curved" else (-r, r)
            mb.poly([(p1[0], p1[1], z0), (p0[0], p0[1], z0), (p0[0], p0[1], z1), (p1[0], p1[1], z1)], wall)
    me = mb.finish(name, max(0.1, r), max(b[1] for b in bands))
    ob = bpy.data.objects.new(name, me)
    collection.objects.link(ob)
    for s in SLOTS:
        ob[s] = srgb_to_lin(hex_rgba(slots.get(s, "#b0b0b0")))
    return ob


# ------------------------------------------------------------------ rebuild originals
RB = coll("REBUILD")
rebuilt = {}
groups = {}            # main key -> objects of that building (faces + corner piece), for glTF export
xoff = 0.0
for bk in LIB["buildings"]:
    B = BJ[bk]
    if B.get("corner"):
        continue      # side faces are attached to their main building below
    kw = stack_kw(bk, B)
    ob = plot_object("REBUILD_" + bk.replace("/", "_"), RB, B["material_slots"], **kw)
    ob.location.x = xoff
    rebuilt[bk] = ob
    groups[bk] = [ob]
    W = max(m["w"] for m in B["modules"].values())
    # v5: detected corner type on this main face (wide frame) -> chamfer / curved corner module
    cj = os.path.join(DATA5, *bk.split("/"), "corner.json")
    cinfo = jload(cj)["sides"] if os.path.exists(cj) else {}
    # side faces (corner): rotate -90 deg about Z at the main face's left edge
    for sf in B.get("side_faces") or []:
        sk = bk.split("/")[0] + "/" + sf
        if sk not in BJ:
            continue
        S = BJ[sk]
        kws = stack_kw(sk, S)
        so = plot_object("REBUILD_" + sk.replace("/", "_"), RB, S["material_slots"], **kws)
        Ws = max(m["w"] for m in S["modules"].values())
        side = (S.get("corner") or {}).get("side", "left")
        ci = cinfo.get(side, {})
        ctype = ci.get("type") if ci.get("corner") else None
        if ctype not in ("curved", "chamfer"):
            ctype = "curved" if (S.get("corner") or {}).get("curved") else None
        r = float(ci.get("radius_m") or 1.2) if ctype == "curved" else (1.0 if ctype == "chamfer" else 0.0)
        if side == "left":
            so.rotation_euler.z = -math.pi / 2; so.location = (xoff - r, Ws + r, 0)
        else:
            so.rotation_euler.z = math.pi / 2; so.location = (xoff + W + r, r, 0)
        rebuilt[sk] = so
        groups[bk].append(so)
        if ctype:
            cp = corner_piece("CORNER_" + sk.replace("/", "_"), z_bands(bk, B), ctype, r, B["material_slots"], RB)
            if side == "left":
                cp.location = (xoff, 0, 0)
            else:
                cp.scale.x = -1; cp.location = (xoff + W, 0, 0)
            groups[bk].append(cp)
            B["v5_corner_built"] = {"side": side, "type": ctype, "radius_m": r}
    xoff += W + 6.0

# ------------------------------------------------------------------ random street (GN random mode)
STC = coll("STREET")
rng = random.Random(SEED)
S = LIB["stats"]
widths = [w for w in (S.get("width") or {}).get("values", []) if w] or [5.0]
maxf = int(max((S.get("floors_total") or {}).get("values", [5]) or [5]))
x = 0.0
for k in range(10):
    sc = rng.choice(LIB["schemes"])["slots"]
    w = max(3.5, min(12.0, rng.choice(widths) * rng.uniform(0.85, 1.15)))
    ob = plot_object(f"STREET_{k:02d}", STC, sc, Random=True, Seed=SEED * 100 + k, Width=w, **{"Max floors": max(2, maxf - 1),
                     "p A": float(S.get("p_A") or 0.4), "p T": float(S.get("p_T") or 0.7)})
    ob.location = (x, 40.0, 0)
    x += w + 0.02

# ------------------------------------------------------------------ ray-cast grids of the rebuilt buildings (validation)
dg = bpy.context.evaluated_depsgraph_get()
step = 0.05
for bk, ob in rebuilt.items():
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    if len(me.vertices) == 0:
        ev.to_mesh_clear(); continue
    co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
    xmin, xmax = co[:, 0].min(), co[:, 0].max(); zmax = co[:, 2].max()
    nx, nz = int((xmax - xmin) / step) + 1, int(zmax / step) + 1
    depth = np.full((nz, nx), np.nan, np.float32); slot = np.full((nz, nx), -1, np.int16)
    mi = [p.material_index for p in me.polygons]
    for j in range(nz):
        z = zmax - (j + 0.5) * step
        for i in range(nx):
            xx = xmin + (i + 0.5) * step
            hit, loc, nrm, fi = ev.ray_cast(Vector((xx, -10.0, z)), Vector((0, 1, 0)))
            if hit:
                depth[j, i] = -loc.y; slot[j, i] = mi[fi]
    ev.to_mesh_clear()
    d = os.path.join(OUT4, *bk.split("/"))
    np.savez_compressed(os.path.join(d, "gn_grid.npz"), depth=depth, slot=slot, step=step, x0=xmin, zmax=zmax, slots=np.array(SLOTS))
    print("grid", bk, depth.shape, flush=True)

# ------------------------------------------------------------------ renders
scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items] else "BLENDER_EEVEE"
scene.render.resolution_percentage = 100
world = bpy.data.worlds.new("w"); scene.world = world; world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.85, 0.88, 0.92, 1); world.node_tree.nodes["Background"].inputs[1].default_value = 0.8
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); scene.collection.objects.link(sun)
sun.data.energy = 3.0; sun.rotation_euler = (math.radians(55), 0, math.radians(-35))
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); scene.collection.objects.link(cam); scene.camera = cam
cam.data.type = "ORTHO"
for bk, ob in rebuilt.items():
    if BJ[bk].get("corner"):
        continue
    for o2 in list(RB.objects) + list(STC.objects):
        o2.hide_render = o2 is not ob and not (o2.name.startswith("REBUILD_" + bk.split("/")[0]) and o2.location.x == ob.location.x)
    ev = ob.evaluated_get(dg); bb = [ev.matrix_world @ Vector(c) for c in ev.bound_box]
    xs_ = [p.x for p in bb]; zs_ = [p.z for p in bb]
    W, H = max(xs_) - min(xs_), max(zs_) - min(zs_)
    if H <= 0:
        continue
    cam.data.ortho_scale = max(W, H) * 1.08
    cam.location = ((max(xs_) + min(xs_)) / 2, -30, (max(zs_) + min(zs_)) / 2); cam.rotation_euler = (math.radians(90), 0, 0)
    scene.render.resolution_x = int(900 * W / max(W, H)) + 40; scene.render.resolution_y = int(900 * H / max(W, H)) + 40
    scene.render.filepath = os.path.join(OUT4, *bk.split("/"), "gn_front.png")
    bpy.ops.render.render(write_still=True)
    print("rendered", scene.render.filepath, flush=True)
# corner buildings: 3/4 view with the side face
for bk, ob in rebuilt.items():
    B = BJ[bk]
    if B.get("corner") or not B.get("side_faces"):
        continue
    for o2 in list(RB.objects) + list(STC.objects):
        o2.hide_render = o2 not in groups.get(bk, [ob])
    ev = ob.evaluated_get(dg); bb = [ev.matrix_world @ Vector(c) for c in ev.bound_box]
    zt = max(p.z for p in bb); x0b = min(p.x for p in bb); x1b = max(p.x for p in bb)
    cam.data.type = "PERSP"; cam.data.lens = 24
    cam.location = (x0b - 14, -16, 1.6)
    d = Vector(((x0b + x1b) / 2 - 4, 4, zt * 0.45)) - cam.location
    cam.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x, scene.render.resolution_y = 900, 1100
    scene.render.filepath = os.path.join(OUT4, *bk.split("/"), "gn_34.png")
    bpy.ops.render.render(write_still=True)
    print("rendered", scene.render.filepath, flush=True)
# street, perspective
for o2 in list(RB.objects) + list(STC.objects):
    o2.hide_render = not o2.name.startswith("STREET_")
cam.data.type = "PERSP"; cam.data.lens = 28
cam.location = (x * 0.12, 40 - 30, 1.6); cam.rotation_euler = (math.radians(100), 0, math.radians(-40))
scene.render.resolution_x, scene.render.resolution_y = 1600, 900
scene.render.filepath = os.path.join(RUNDIR, "street.png")
bpy.ops.render.render(write_still=True)
for o2 in list(RB.objects) + list(STC.objects):
    o2.hide_render = False

# ------------------------------------------------------------------ v5: glTF per building for the three.js viewer
# GN applied; textured modules keep their photo; slot materials (object-attribute colour) are re-coloured in the page
if V5:
    for bk, obs in groups.items():
        bpy.ops.object.select_all(action="DESELECT")
        x0 = obs[0].location.x
        for o in obs:
            o.location.x -= x0
            o.select_set(True)
        bpy.context.view_layer.objects.active = obs[0]
        p = os.path.join(OUT4, *bk.split("/"), "model.glb")
        try:
            bpy.ops.export_scene.gltf(filepath=p, export_format="GLB", use_selection=True, export_apply=True,
                                      export_yup=True, export_materials="EXPORT")
            print("glb", p, flush=True)
            json.dump({"x_offset": x0, "objects": [o.name for o in obs]}, open(os.path.join(os.path.dirname(p), "model.json"), "w"))
        except Exception as ex:
            print("glb FAILED", bk, ex, flush=True)
        for o in obs:
            o.location.x += x0
    for bk, B in BJ.items():
        if B.get("v5_corner_built"):
            pj = os.path.join(OUT4, *bk.split("/"), "building.json")
            J = jload(pj); J["v5_corner_built"] = B["v5_corner_built"]
            json.dump(J, open(pj, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
bpy.ops.wm.save_as_mainfile(filepath=BLEND)
print("saved", BLEND)
