"""
v5 step 7 (note v5 section 5): elevations that only show the wall structure and its classification.

  elevation5.svg       full facade (n_draw floors): silhouette outline, slab lines, bay lines, openings,
                       depth-level blocks (grey; measured solid / default dashed), material zones (right strip)
  elevation5_type.svg  type view = GN input: B, every M type once, T, A, with x n
  elev_overlay.svg     the same drawing in the photo frame (rect px) for overlaying on clean.jpg
Labels sit outside the drawing (right column: module, height, x n; left: metre ruler); nothing is written inside.
Large buildings (floors drawn < 60 px or > 6 bays) are simplified: outline + slabs + bays + blocks >= 0.3 m only.

  python elev5.py [keys...]
"""
import os, sys, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "v4"))
os.environ.setdefault("FACADE_V5", "1")
from common4 import *          # noqa

ROLE_FILL = {"B": "#f6d7b0", "M": "#cfe3f7", "T": "#e3d3f2", "A": "#d8ead2"}
D_FILL = {"D-1": "#6b6b6b", "D0": "#ffffff", "D+1": "#e3e3e3", "D+2": "#c4c4c4", "D+3": "#9a9a9a"}
S = 40.0                       # svg px per metre


def opening_path(X, Y, Wd, Hd, shape):
    if shape == "arch":
        r = Wd / 2
        return f'M{X:.1f},{Y + Hd:.1f} L{X:.1f},{Y + r:.1f} A{r:.1f},{r:.1f} 0 0 1 {X + Wd:.1f},{Y + r:.1f} L{X + Wd:.1f},{Y + Hd:.1f} Z'
    if shape == "circle":
        return f'M{X:.1f},{Y + Hd / 2:.1f} a{Wd / 2:.1f},{Hd / 2:.1f} 0 1 0 {Wd:.1f},0 a{Wd / 2:.1f},{Hd / 2:.1f} 0 1 0 {-Wd:.1f},0'
    return f'M{X:.1f},{Y:.1f} h{Wd:.1f} v{Hd:.1f} h{-Wd:.1f} Z'


def draw_module(o, mod, x0, ybot, sx, sy, simple):
    """module with its bottom-left at (x0, ybot) in svg px; sx/sy px per metre"""
    bx0 = mod.get("bay_x0") or [b * mod["unit_w"] for b in range(mod["bays"])]
    for b, bx in enumerate(bx0):
        ox = x0 + bx * sx
        if b > 0:
            o["bay"].append(f'<line x1="{ox:.1f}" y1="{ybot - mod["h"] * sy:.1f}" x2="{ox:.1f}" y2="{ybot:.1f}"/>')
        for e in sorted(mod.get("relief", []), key=lambda e: e["depth"]):
            if simple and abs(e["depth"]) < 0.3:
                continue
            X, Y, Wd, Hd = ox + e["x"] * sx, ybot - (e["y"] + e["h"]) * sy, e["w"] * sx, e["h"] * sy
            dash = "" if e.get("measured") else ' stroke-dasharray="4 3"'
            o["S"].append(f'<rect x="{X:.1f}" y="{Y:.1f}" width="{Wd:.1f}" height="{Hd:.1f}" fill="{D_FILL.get(e["D"], "#ddd")}"{dash}>'
                          f'<title>{e["cls"]} {e["depth"]:+.2f} m {e["D"]}</title></rect>')
        if simple:
            continue
        for e in mod["openings"]:
            X, Y, Wd, Hd = ox + e["x"] * sx, ybot - (e["y"] + e["h"]) * sy, e["w"] * sx, e["h"] * sy
            dash = "" if e.get("measured") else ' stroke-dasharray="4 3"'
            o["O"].append(f'<path d="{opening_path(X, Y, Wd, Hd, e["shape"])}" fill="{D_FILL[e["D"]]}" fill-opacity="0.55"{dash}>'
                          f'<title>{e["infill"]} {e["w"]:.2f}×{e["h"]:.2f} m {e["depth"]:+.2f}</title></path>')
            if e["infill"] == "I_shutter":
                for t in range(1, max(2, int(Hd / 6))):
                    o["I"].append(f'<line x1="{X:.1f}" y1="{Y + t * 6:.1f}" x2="{X + Wd:.1f}" y2="{Y + t * 6:.1f}"/>')
            elif e["w"] > 0.9 and e["infill"] in ("I_window", "I_storefront"):
                o["I"].append(f'<line x1="{X + Wd / 2:.1f}" y1="{Y:.1f}" x2="{X + Wd / 2:.1f}" y2="{Y + Hd:.1f}"/>')


def sequence(B, type_view):
    """[(role, module_name or None, n_label, state)] bottom -> top"""
    seq = []
    for e in B["stack"]:
        names = e.get("group") or ([e["module"]] if e.get("module") else [])
        if e["state"] != "present" or not names:
            seq.append((e["role"], None, "", e["state"]))
            continue
        reps = 1 if type_view else e.get("n_draw", e.get("n", 1))
        for r in range(reps):
            for nm in names:
                lab = f"×{e.get('n_draw', e.get('n', 1))}" if (e.get("n_draw", e.get("n", 1)) > 1 and (type_view or r == 0)) else ""
                seq.append((e["role"], nm, lab, "present"))
    return seq


def svg(B, mats, sil, type_view, simple):
    mods = B["modules"]
    W = max((m["w"] for m in mods.values()), default=5.0)
    seq = sequence(B, type_view)
    gapm = 0.6 if type_view else 0.0
    total = sum(mods[nm]["h"] + gapm for _, nm, _, _ in seq if nm) + 0.6
    top_extra = 0.0
    if sil and not type_view:
        top_extra = max(0.0, max(sil.get("top_profile_m") or [0]) - sil.get("top_m", 0)) if False else 0.0
    L, R, T = 60, 230, 30
    Hpx = total * S + T + 50
    o = {k: [] for k in ("band", "S", "O", "I", "bay", "slab", "lab", "ruler", "outline", "mat")}
    y = T + total * S
    xs0 = L
    for role, nm, lab, state in seq:
        if not nm:
            o["lab"].append(f'<text x="{xs0 + W * S + 16:.0f}" y="{y - 4:.0f}" fill="#888">{role}：{ {"unobserved": "看不清", "absent": "看不到"}.get(state, state)}</text>')
            o["slab"].append(f'<line x1="{xs0}" y1="{y:.1f}" x2="{xs0 + W * S:.1f}" y2="{y:.1f}" stroke-dasharray="6 5" stroke="#999"/>')
            continue
        m = mods[nm]
        h = m["h"] * S
        o["band"].append(f'<rect x="{xs0}" y="{y - h:.1f}" width="{W * S:.1f}" height="{h:.1f}" fill="{ROLE_FILL[role]}"/>')
        draw_module(o, m, xs0, y, S, S, simple)
        o["slab"].append(f'<line x1="{xs0}" y1="{y:.1f}" x2="{xs0 + W * S:.1f}" y2="{y:.1f}"/>')
        mt = mats.get(nm)
        if mt:
            o["mat"].append(f'<rect x="{xs0 + W * S + 4:.1f}" y="{y - h:.1f}" width="8" height="{h:.1f}" fill="{mt}"><title>牆面主材質 {mt}</title></rect>')
        o["lab"].append(f'<text x="{xs0 + W * S + 18:.0f}" y="{y - h / 2 + 4:.0f}">{nm}　{m["h"]:.2f} m {lab}</text>')
        y -= h + gapm * S
    # silhouette outline (full view): facade box + measured top profile + side protrusions
    if sil and not type_view:
        ybase = T + total * S
        prof = sil.get("top_profile_m") or []
        if prof:
            top_scale = sil["top_m"]
            pts = " ".join(f"{xs0 + i / max(1, len(prof) - 1) * W * S:.1f},{ybase - min(p, top_scale + 3) / top_scale * (total - 0.6) * S:.1f}"
                           for i, p in enumerate(prof))
            o["outline"].append(f'<polyline points="{pts}" fill="none" stroke="#d07000" stroke-width="1.5"><title>照片中的建物上緣 (天空 + 深度)</title></polyline>')
        for sp in sil.get("side_protrusions", []):
            X = xs0 + sp["x_m"] * S
            o["outline"].append(f'<rect x="{X:.1f}" y="{ybase - (sp["y_m"] + sp["h_m"]) * S:.1f}" width="{sp["w_m"] * S:.1f}" height="{sp["h_m"] * S:.1f}" '
                                f'fill="none" stroke="#008b8b" stroke-dasharray="5 3"><title>側面突出 (候選) {sp["depth_m"]:+.2f} m</title></rect>')
    o["outline"].append(f'<rect x="{xs0}" y="{T + 0.6 * S:.1f}" width="{W * S:.1f}" height="{(total - 0.6) * S:.1f}" fill="none" stroke="#000" stroke-width="1.6"/>')
    # metre ruler
    for mm in range(0, int(total) + 1):
        yy = T + total * S - mm * S
        o["ruler"].append(f'<line x1="{L - 10}" y1="{yy:.1f}" x2="{L - 2}" y2="{yy:.1f}"/>')
        if mm % 2 == 0 or total < 12:
            o["ruler"].append(f'<text x="{L - 14}" y="{yy + 4:.1f}" text-anchor="end">{mm}</text>')
    Wpx = L + W * S + R
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {Wpx:.0f} {Hpx:.0f}" width="{Wpx:.0f}" height="{Hpx:.0f}" '
            f'font-family="Noto Sans TC, Microsoft JhengHei, sans-serif" font-size="13">')
    body = [head, '<rect width="100%" height="100%" fill="#fff"/>',
            '<g>' + "".join(o["band"]) + '</g>',
            '<g stroke="#333" stroke-width="0.8">' + "".join(o["S"]) + '</g>',
            '<g stroke="#1f4e8c" stroke-width="0.9">' + "".join(o["O"]) + '</g>',
            '<g stroke="#1f4e8c" stroke-width="0.5">' + "".join(o["I"]) + '</g>',
            '<g stroke="#6a8fbf" stroke-width="0.8" stroke-dasharray="3 4">' + "".join(o["bay"]) + '</g>',
            '<g stroke="#000" stroke-width="1.2">' + "".join(o["slab"]) + '</g>',
            '<g>' + "".join(o["outline"]) + "".join(o["mat"]) + '</g>',
            '<g stroke="#555" fill="#555" font-size="11">' + "".join(o["ruler"]) + f'<text x="{L - 14}" y="{T - 10}" text-anchor="end">m</text></g>',
            '<g fill="#222">' + "".join(o["lab"]) + '</g>',
            "</svg>"]
    return "\n".join(body)


def overlay(B, Wpx, Hpx):
    """the module drawings at their real bands in the photo frame (rect px)"""
    ppm = B["px_per_m"]
    o = {k: [] for k in ("band", "S", "O", "I", "bay", "slab", "lab", "ruler", "outline", "mat")}
    for b in B["bands_px"]:
        nm = b.get("module")
        o["slab"].append(f'<line x1="0" y1="{b["y1"]}" x2="{Wpx}" y2="{b["y1"]}"/><line x1="0" y1="{b["y0"]}" x2="{Wpx}" y2="{b["y0"]}"/>')
        if not nm:
            continue
        m = B["modules"][nm]
        sy = (b["y1"] - b["y0"]) / max(1e-6, m["h"])
        draw_module(o, m, 0, b["y1"], ppm, sy, False)
    sw = max(1.5, Wpx / 400)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {Wpx} {Hpx}" preserveAspectRatio="none">'
            f'<g stroke="#ff3b30" stroke-width="{sw:.1f}" fill="#ff3b30" fill-opacity="0.18">' + "".join(o["S"]) + '</g>'
            f'<g stroke="#00b7ff" stroke-width="{sw:.1f}" fill="none">' + re.sub(r'fill="#[0-9a-fA-F]+" fill-opacity="0\.55"', 'fill="none"', "".join(o["O"])) + '</g>'
            f'<g stroke="#00b7ff" stroke-width="{sw / 2:.1f}" stroke-dasharray="{sw * 3:.0f} {sw * 3:.0f}">' + "".join(o["bay"]) + '</g>'
            f'<g stroke="#ffd60a" stroke-width="{sw * 1.4:.1f}">' + "".join(o["slab"]) + '</g></svg>')


def run(key):
    d4 = os.path.join(OUT4, *key.split("/")); d2 = bdir2(key)
    B = jload(os.path.join(d4, "building.json"))
    mats = {}
    mp = os.path.join(d4, "materials.json")
    if os.path.exists(mp):
        for md in jload(mp)["modules"]:
            if md["materials"]:
                mats[md["role"]] = max(md["materials"], key=lambda t: t["share"])["mean"]["hex"]
    sp = os.path.join(d2, "silhouette.json")
    sil = jload(sp) if os.path.exists(sp) else None
    st = {e["role"]: e for e in B["stack"]}
    nfl = sum(e.get("n_draw", e.get("n", 1)) * len(e.get("group") or [1]) for e in B["stack"] if e["state"] == "present")
    floor_px = 3.0 * 900 / max(1.0, sum(m["h"] for m in B["modules"].values()) * max(1, nfl) / max(1, len(B["modules"])))
    simple = B["bays"]["count"] > 6 or nfl > 10 or floor_px < 60
    open(os.path.join(d4, "elevation5.svg"), "w", encoding="utf-8").write(svg(B, mats, sil, False, simple))
    open(os.path.join(d4, "elevation5_type.svg"), "w", encoding="utf-8").write(svg(B, mats, sil, True, False))
    from PIL import Image
    Wp, Hp = Image.open(os.path.join(d2, "rect.jpg")).size
    open(os.path.join(d4, "elev_overlay.svg"), "w", encoding="utf-8").write(overlay(B, Wp, Hp))
    B["elevation5"] = {"simplified": bool(simple), "floors_drawn": nfl}
    jdump(B, os.path.join(d4, "building.json"))
    return simple


if __name__ == "__main__":
    for k in (sys.argv[1:] or [k for k in M5 if os.path.exists(os.path.join(OUT4, *k.split('/'), 'building.json'))]):
        try:
            print(k, "simplified" if run(k) else "full", flush=True)
        except Exception as ex:
            import traceback; traceback.print_exc(); print("FAILED", k, ex)
