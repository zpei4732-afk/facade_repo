"""
v3 - per-module element geometry (GN-ready JSON), Fig-2 front elevation, Fig-3 side profile.

Metres, module origin = bottom-left on the facade plane, x right, y up, depth + toward street.
  * openings / grilles / slots / blocks / relief from SAM 3 (base + extra pass), fitted to
    rect | rounded | arch | circle | capsule  (rect unless the mask clearly says otherwise)
  * wall relief also from shadow-merged material regions (band / pier / panel)
  * posts next to a rolling shutter -> shutter_rail (shutter statistics, not building structure)
  * typical floors averaged over repeats; identical horizontal units (x_units) averaged + replicated
  * corner buildings: side face is its own facade (side view = the real second elevation)
"""
import os, sys, json, math
import numpy as np, cv2
from PIL import Image
from common import *
from shapes import fit_shape, material_map
from facade_depth import element_depth

CUR = {"dir": None}  # building dir for depth lookups

STROKE, FILL, SIGNC, RELIEF, FENCEC, SHUT = "#3b3b8f", "#c9c8dc", "#e07a1f", "#6a6aa8", "#b0307a", "#9fb4c8"
OVR = json.load(open(os.path.join(HERE, "stack_overrides.json"), encoding="utf-8"))
ANN = {}
for _f in sorted(__import__("glob").glob(os.path.join(ROOT, "annotations", "batch*.json"))):
    ANN.update(json.load(open(_f, encoding="utf-8")))


def ann_of(photo, bid):
    return next((b for b in ANN.get(photo, {}).get("buildings", []) if b["id"] == bid), {})
XU = json.load(open(os.path.join(HERE, "x_units.json"), encoding="utf-8")) if os.path.exists(os.path.join(HERE, "x_units.json")) else {}

FAMILIES = [("opening", ("window", "storefront", "door")), ("arch", ("arch",)), ("shutter", ("shutter",)),
            ("grille", ("grille",)), ("slot", ("slot",)), ("block", ("block",)), ("frame", ("frame",)),
            ("pilaster", ("column", "pilaster")), ("fin", ("fin",)), ("ledge", ("ledge",)), ("balcony_wall", ("balcony_wall",)),
            ("planter", ("planter",)), ("canopy", ("canopy",)), ("ac", ("ac",)), ("awning", ("awning",)),
            ("railing", ("railing",)), ("shutter_box", ("shutter_box",)),
            ("fence", ("fence",)), ("gate", ("gate",)), ("pier_gate", ("pier_gate",))]
SIZE = {"opening": (0.25, 99, 0.25, 99), "arch": (0.3, 99, 0.4, 99), "shutter": (0.3, 99, 0.8, 99), "grille": (0.4, 99, 0.4, 99),
        "slot": (0.3, 99, 0.03, 0.45), "block": (0.04, 0.5, 0.04, 0.6), "frame": (0.5, 99, 0.5, 99),
        "pilaster": (0.06, 1.2, 0.8, 99), "fin": (0.05, 0.8, 0.8, 99), "ledge": (0.8, 99, 0.04, 0.6),
        "balcony_wall": (0.8, 99, 0.3, 1.6), "planter": (0.4, 99, 0.2, 1.2), "canopy": (0.5, 99, 0.05, 1.0),
        "ac": (0.35, 1.3, 0.25, 1.0), "awning": (0.8, 99, 0.05, 1.3), "railing": (0.6, 99, 0.5, 1.6),
        "sign": (0.3, 99, 0.15, 99), "letters": (0.05, 99, 0.05, 99), "shutter_box": (0.5, 99, 0.1, 0.7),
        "fence": (0.5, 99, 0.3, 99), "gate": (0.5, 99, 0.8, 99), "pier_gate": (0.15, 1.2, 0.8, 99)}
CLS_OF = {"opening": None, "pilaster": "pilaster"}


def box_iou(a, b):
    ix = max(0, min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"]))
    iy = max(0, min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"]))
    i = ix * iy
    return i / (a["w"] * a["h"] + b["w"] * b["h"] - i + 1e-9)


def covered(e, ks):
    if not ks:
        return 0.0
    X, Y = np.meshgrid(np.linspace(e["x"], e["x"] + e["w"], 12), np.linspace(e["y"], e["y"] + e["h"], 12))
    c = np.zeros_like(X, bool)
    for k in ks:
        c |= (X >= k["x"]) & (X <= k["x"] + k["w"]) & (Y >= k["y"]) & (Y <= k["y"] + k["h"])
    return c.mean()


ORDER = ["storefront", "door", "shutter", "arch", "window", "grille", "frame", "slot", "block", "pilaster", "fin", "ledge",
         "balcony_wall", "planter", "canopy", "railing", "awning", "ac", "sign", "letters", "shutter_box", "fence", "gate",
         "pier_gate", "band", "pier", "panel", "recess"]
SAME = [{"storefront", "door", "shutter", "window", "arch"}, {"block", "pilaster", "slot", "fin"},
        {"awning", "railing", "ac", "grille", "shutter", "balcony_wall", "canopy"}, {"sign"}, {"ledge", "band", "canopy"},
        {"pier", "pilaster", "fin"}, {"fence", "gate", "pier_gate"}, {"band", "pier", "panel", "recess"}]


def resolve(elems):
    elems = sorted(elems, key=lambda e: (ORDER.index(e["cls"]) if e["cls"] in ORDER else 99, -e["score"]))
    keep = []
    for e in elems:
        fam = [k for k in keep if any(e["cls"] in f and k["cls"] in f for f in SAME) or e["cls"] == k["cls"]]
        lim = 0.5 if ELEM.get(e["cls"], {}).get("kind") == "relief" else 0.6
        if any(box_iou(e, k) > 0.45 for k in fam) or covered(e, fam) > lim:
            continue
        if e["cls"] == "window" and any(k["cls"] == "grille" and box_iou(e, k) > 0.4 for k in keep):
            e["behind"] = "grille"
        keep.append(e)
    # material relief must not duplicate SAM elements
    keep = [e for e in keep if not (e["cls"] in ("band", "pier", "panel", "recess") and
                                    covered(e, [k for k in keep if k["cls"] not in ("band", "pier", "panel", "recess")]) > 0.5)]
    # a frame that coincides with its window takes the window's shape (blobby frame masks were faking round corners)
    for e in keep:
        if e["cls"] == "frame":
            w_ = [k for k in keep if k["cls"] in ("window", "arch") and box_iou(e, k) > 0.85]
            if w_:
                e["shape"], e["r"] = w_[0]["shape"], w_[0].get("r", 0.0)
    # posts beside a shutter belong to the shutter
    shut = [k for k in keep if k["cls"] == "shutter"]
    for e in keep:
        if e["cls"] in ("pilaster", "pier", "fin", "pier_gate") and shut:
            for s in shut:
                gap = max(s["x"] - (e["x"] + e["w"]), e["x"] - (s["x"] + s["w"]))
                ov = max(0, min(e["y"] + e["h"], s["y"] + s["h"]) - max(e["y"], s["y"])) / max(1e-6, min(e["h"], s["h"]))
                if gap < 0.3 and ov > 0.5 and e["h"] > 0.5 * s["h"]:
                    e["cls"] = "shutter_rail"
                    break
    # an "opening" standing >= 40 cm in front of the wall is an occluder (bus, van, parked object), not facade
    keep = [e for e in keep if not (ELEM.get(e["cls"], {}).get("kind") == "opening" and e.get("depth_meas")
                                    and e["depth_meas"]["significant"] and e["depth_meas"]["offset_m"] > 0.4)]
    for e in keep:
        prior = ELEM.get(e["cls"], {"depth": 0})["depth"]
        dm = e.get("depth_meas")
        # measurement contradicting the element's physical sign -> keep the class default, flag it
        if dm and dm["significant"] and prior != 0 and np.sign(dm["offset_m"]) != np.sign(prior) and e.get("from") != "depth":
            e["depth_flag"] = f"measured {dm['offset_m']:+.2f} m contradicts class"
            dm = None
        # measured (Depth Pro) offset when it rises above the local wall noise and is physically plausible
        # see-through elements (bars, railings, fences): depth sees the wall behind them -> keep the prior
        if dm and dm["significant"] and abs(dm["offset_m"]) < 2.5 and e["cls"] not in ("panel", "grille", "railing", "fence", "gate"):
            e["depth"], e["depth_src"] = dm["offset_m"], "DepthPro"
        else:
            e["depth"], e["depth_src"] = prior, "prior"
        e["depth_prior"] = prior
    return keep


def sam_elems(insts, y0, y1, W, ppm, base=False, crop=None):
    Hs = y1 - y0
    out = []
    gyx = None
    if crop is not None:
        g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gyx = (np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)), np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)))
    for fam, classes in FAMILIES:
        U = np.zeros((Hs, W), bool)
        best = 0.0
        for ins in insts:
            if ins["cls"] not in classes:
                continue
            x, y, w, h = ins["box"]
            cy = y + h / 2
            if fam != "sign" and not (y0 <= cy < y1):
                continue
            t, b = max(y, y0), min(y + h, y1)
            if b - t < 3:
                continue
            U[t - y0:b - y0, x:x + w] |= ins["m"][t - y:b - y, :max(0, W - x)]
            best = max(best, ins["score"])
        if not U.any():
            continue
        k = max(3, int(0.04 * ppm)) | 1
        U = cv2.morphologyEx(U.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(U, 8)
        mw0, mw1, mh0, mh1 = SIZE[fam]
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            wm, hm = w / ppm, h / ppm
            if not (mw0 <= wm <= mw1 and mh0 <= hm <= mh1):
                continue
            if a < 0.35 * w * h and fam not in ("frame", "letters", "railing", "fence", "gate"):
                continue
            cls = fam
            if fam == "opening":
                cls = "storefront" if (base and hm > 1.6) else ("door" if hm > 1.8 and wm < 1.5 else "window")
            if fam == "shutter" and gyx is not None:
                # a rolling shutter = horizontal slats -> vertical gradients dominate; ironwork windows do not
                mk = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
                ke = max(3, int(0.15 * min(w, h))) | 1
                mk = cv2.erode(mk, np.ones((ke, ke), np.uint8)).astype(bool)   # interior only (frame edges excluded)
                if mk.sum() > 50:
                    ey, ex = gyx[0][y:y + h, x:x + w][mk].mean(), gyx[1][y:y + h, x:x + w][mk].mean()
                else:
                    ey, ex = 1.0, 0.0
                if ey < 1.8 * ex:
                    cls = "grille"
            if fam == "pilaster" and hm < 2.0 * wm:
                continue  # SAM 'pillar' on planters / boxes: a pilaster is tall
            shape, r = fit_shape(lab[y:y + h, x:x + w] == i, fam if fam != "opening" else "window", ppm)
            if fam == "arch":
                # SAM 'arched window' fires on plain windows: keep the arch only if the mask itself is arched
                s2, r2 = fit_shape(lab[y:y + h, x:x + w] == i, "window", ppm)
                cls, shape, r = ("arch", "arch", w / 2) if s2 == "arch" else ("window", "rect", 0.0)
            dm = element_depth(CUR["dir"], x, y0 + y, x + w, y0 + y + h) if CUR["dir"] else None
            out.append({"cls": cls, "score": round(best, 3), "shape": shape, "x": round(x / ppm, 3),
                        "y": round((Hs - (y + h)) / ppm, 3), "w": round(wm, 3), "h": round(hm, 3), "r": round(r / ppm, 3),
                        **({"depth_meas": dm} if dm else {})})
    return out


def relief_from_materials(img, valid_mod, elem_mask, ppm):
    """Rectilinear wall-relief regions from shadow-merged material clusters (non-background only)."""
    lm, mats, _ = material_map(img, valid_mod & ~elem_mask)
    if len(mats) < 2:
        return []
    out = []
    Hs, W = lm.shape
    for gi in range(1, len(mats)):  # 0 = dominant wall material (background)
        m = (lm == gi).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            wm, hm = w / ppm, h / ppm
            if wm < 0.15 or hm < 0.12 or a < 0.55 * w * h:
                continue
            cls = "band" if wm / hm >= 3 else ("pier" if hm / wm >= 3 else "panel")
            if cls == "panel" and (wm * hm) < 0.4:
                continue
            out.append({"cls": cls, "score": 0.5, "shape": "rect", "x": round(x / ppm, 3), "y": round((Hs - (y + h)) / ppm, 3),
                        "w": round(wm, 3), "h": round(hm, 3), "r": 0.0, "material": gi})
    return out


def relief_from_depth(y0, y1, W, ppm, emask):
    """Structure the depth map shows but no SAM element / material region covers (ledges, fins, frames, recesses)."""
    d = CUR["dir"]
    p = os.path.join(d, "depth.npz") if d else None
    if not p or not os.path.exists(p):
        return []
    z = np.load(p)
    rel = z["relief"].astype(np.float32); st = int(z["step"])
    a, b = y0 // st, max(y0 // st + 1, y1 // st)
    sub = rel[a:b]
    if sub.size == 0:
        return []
    cpm = max(2.0, ppm / st)
    v = np.isfinite(sub)
    lp = cv2.GaussianBlur(np.where(v, sub, 0), (0, 0), 1.5 * cpm) / np.maximum(cv2.GaussianBlur(v.astype(np.float32), (0, 0), 1.5 * cpm), 1e-6)
    hp = cv2.GaussianBlur(np.where(v, sub - lp, 0), (0, 0), 1.0)
    em = cv2.resize(emask.astype(np.uint8), (hp.shape[1], hp.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    wallv = hp[v & ~em]
    if len(wallv) < 100:
        return []
    noise = 1.4826 * float(np.median(np.abs(wallv - np.median(wallv))))
    thr = max(0.07, 3.0 * noise)
    out = []
    Hs = y1 - y0
    for sgn in (1, -1):
        m = ((sgn * hp) > thr) & v & ~em
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            x, y, w, h, ar = stats[i]
            wm, hm = w * st / ppm, h * st / ppm
            if min(wm, hm) < 0.08 or wm * hm < 0.06 or ar < 0.5 * w * h:
                continue
            off = float(np.median(hp[lab == i]))
            cls = ("band" if wm / hm >= 3 else "pier" if hm / wm >= 3 else "panel") if sgn > 0 else "recess"
            out.append({"cls": cls, "score": 0.5, "shape": "rect", "x": round(x * st / ppm, 3),
                        "y": round((Hs - (y + h) * st) / ppm, 3), "w": round(wm, 3), "h": round(hm, 3), "r": 0.0,
                        "from": "depth", "depth_meas": {"offset_m": round(off, 3), "noise_m": round(noise, 3), "significant": True}})
    return out


def regularise(elems, tol=0.08):
    for key in ("x", "y"):
        ext = "w" if key == "x" else "h"
        vals = sorted(set([e[key] for e in elems] + [round(e[key] + e[ext], 3) for e in elems]))
        groups, cur = [], []
        for v in vals:
            if cur and v - cur[-1] > tol:
                groups.append(cur); cur = []
            cur.append(v)
        if cur:
            groups.append(cur)
        snap = {v: round(float(np.mean(g)), 3) for g in groups for v in g}
        for e in elems:
            a, b = snap[e[key]], snap[round(e[key] + e[ext], 3)]
            if b - a > 0.02:
                e[key], e[ext] = a, round(b - a, 3)
    for c in set(e["cls"] for e in elems):
        grp = [e for e in elems if e["cls"] == c]
        if len(grp) < 2:
            continue
        mw, mh = np.median([e["w"] for e in grp]), np.median([e["h"] for e in grp])
        for e in grp:
            if abs(e["w"] - mw) / mw < 0.15 and abs(e["h"] - mh) / mh < 0.15:
                cx, cy = e["x"] + e["w"] / 2, e["y"] + e["h"] / 2
                e["w"], e["h"] = round(float(mw), 3), round(float(mh), 3)
                e["x"], e["y"] = round(cx - mw / 2, 3), round(cy - mh / 2, 3)
        shapes = [e["shape"] for e in grp]
        maj = max(set(shapes), key=shapes.count)  # identical elements share one shape
        for e in grp:
            e["shape"] = maj
    return elems


def elems_in_span(img, insts, y0, y1, W, ppm, base=False, role=""):
    Hs = y1 - y0
    els = sam_elems(insts, y0, y1, W, ppm, base, crop=img[y0:y1])
    # fence / gate classes only make sense at street level
    if role not in ("base", "fence"):
        for e in els:
            if e["cls"] == "pier_gate":
                e["cls"] = "pilaster"
        els = [e for e in els if e["cls"] not in ("fence", "gate")]
    grilles = [e for e in els if e["cls"] == "grille"]
    els = [e for e in els if not (e["cls"] in ("fence", "gate") and any(box_iou(e, g) > 0.6 for g in grilles))]
    emask = np.zeros((Hs, W), bool)
    for ins in insts:
        x, y, w, h = ins["box"]
        t, b = max(y, y0), min(y + h, y1)
        if b - t > 2:
            emask[t - y0:b - y0, x:x + w] |= ins["m"][t - y:b - y, :max(0, W - x)]
    emask = cv2.dilate(emask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    crop = img[y0:y1]
    valid = crop.max(2) > 6
    els += relief_from_materials(crop, valid, emask, ppm)
    els += relief_from_depth(y0, y1, W, ppm, emask)
    return regularise(resolve(els))


def merge_repeats(lists, n):
    flat = [(i, e) for i, L in enumerate(lists) for e in L]
    used = [False] * len(flat)
    out = []
    for i, (ri, e) in enumerate(flat):
        if used[i]:
            continue
        grp, reps = [e], {ri}
        used[i] = True
        for j in range(i + 1, len(flat)):
            rj, f = flat[j]
            if not used[j] and f["cls"] == e["cls"] and rj not in reps and box_iou(e, f) > 0.35:
                grp.append(f); used[j] = True; reps.add(rj)
        if len(reps) >= max(1, math.ceil(n * 0.5)):
            med = {k: round(float(np.median([g[k] for g in grp])), 3) for k in ("x", "y", "w", "h", "r")}
            shapes = [g["shape"] for g in grp]
            meas = [g["depth"] for g in grp if g.get("depth_src") == "DepthPro"]
            dep, src = (round(float(np.median(meas)), 3), "DepthPro") if len(meas) >= max(1, len(grp) // 2) else (e.get("depth_prior", e["depth"]), "prior")
            out.append({"cls": e["cls"], "score": round(float(np.mean([g["score"] for g in grp])), 3), **med,
                        "shape": max(set(shapes), key=shapes.count), "depth": dep, "depth_src": src,
                        "depth_prior": e.get("depth_prior", e["depth"]), "support": f"{len(reps)}/{n}",
                        **({"behind": e["behind"]} if e.get("behind") else {})})
    return out


def unitise(elems, Wm, n):
    """Identical horizontal units: consensus per unit, replicated n times (elements wider than a unit stay global)."""
    if n < 2:
        return elems, None
    u = Wm / n
    glob, per = [], [[] for _ in range(n)]
    for e in elems:
        if e["w"] > 0.8 * u:
            glob.append(e); continue
        k = int(min(n - 1, max(0, (e["x"] + e["w"] / 2) // u)))
        f = dict(e); f["x"] = round(e["x"] - k * u, 3)
        per[k].append(f)
    cons = merge_repeats(per, n)
    full = list(glob)
    for k in range(n):
        for e in cons:
            f = dict(e); f["x"] = round(e["x"] + k * u, 3)
            full.append(f)
    return full, {"width": round(u, 3), "repeat_x": n, "elements": cons}


# ---------------- SVG ----------------
def shape_svg(e, x, y, w, h, r, **kw):
    a = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
    s = e.get("shape", "rect")
    if s == "circle":
        return f'<ellipse cx="{x + w / 2:.1f}" cy="{y + h / 2:.1f}" rx="{w / 2:.1f}" ry="{h / 2:.1f}" {a}/>'
    if s == "arch":
        rr = w / 2
        return (f'<path d="M{x:.1f},{y + h:.1f} L{x:.1f},{y + rr:.1f} A{rr:.1f},{rr:.1f} 0 0 1 {x + w:.1f},{y + rr:.1f} '
                f'L{x + w:.1f},{y + h:.1f} Z" {a}/>')
    rx = min(h / 2, w / 2) if s == "capsule" else (r if s == "rounded" else 0)
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx:.1f}" {a}/>'


DRAW_SKIP = {"letters", "pipe", "shutter_rail", "shutter_box"}


def draw_elems(elems, H_cm, oy=0.0):
    s = []
    for e in sorted(elems, key=lambda e: ORDER.index(e["cls"]) if e["cls"] in ORDER else 99):
        if e["cls"] in DRAW_SKIP:
            continue
        x, w, h, r = e["x"] * 100, e["w"] * 100, e["h"] * 100, e.get("r", 0) * 100
        y = oy + H_cm - (e["y"] + e["h"]) * 100
        k = ELEM.get(e["cls"], {}).get("kind")
        c = e["cls"]
        if c == "shutter":
            s.append(shape_svg(e, x, y, w, h, r, fill=SHUT, stroke=STROKE, stroke_width=1.0, data_cls=c))
            for t in np.arange(y + 8, y + h, 8):
                s.append(f'<line x1="{x:.1f}" y1="{t:.1f}" x2="{x + w:.1f}" y2="{t:.1f}" stroke="{STROKE}" stroke-width="0.3"/>')
        elif k == "opening":
            s.append(shape_svg(e, x, y, w, h, r, fill=FILL, stroke=STROKE, stroke_width=1.2, data_cls=c))
        elif k == "sign":
            s.append(shape_svg({"shape": "rect"}, x, y, w, h, 0, fill="none", stroke=SIGNC, stroke_width=1.6, data_cls="sign"))
            for t in (0.0, 0.5, 1.0):
                s.append(f'<line x1="{x:.1f}" y1="{y + h * t:.1f}" x2="{x + w:.1f}" y2="{y + h * t:.1f}" stroke="{SIGNC}" '
                         f'stroke-width="{1.6 if t != 0.5 else 0.8}"' + (' stroke-dasharray="4 3"' if t == 0.5 else "") + "/>")
        elif k == "fence":
            s.append(shape_svg(e, x, y, w, h, r, fill="none", stroke=FENCEC, stroke_width=1.4, data_cls=c))
        elif k == "relief":
            s.append(shape_svg(e, x, y, w, h, r, fill="none", stroke=RELIEF, stroke_width=0.9,
                               stroke_dasharray="3 2" if c in ("panel",) else "none", data_cls=c))
        elif c == "grille":
            s.append(shape_svg(e, x, y, w, h, r, fill="none" if e.get("behind") is None else "none", stroke=STROKE,
                               stroke_width=1.2, data_cls=c))
        else:
            s.append(shape_svg(e, x, y, w, h, r, fill="none", stroke=STROKE, stroke_width=1.0, data_cls=c))
    return s


def svg_wrap(body, w, h, pad=20):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-pad} {-pad} {w + 2 * pad:.0f} {h + 2 * pad:.0f}" '
            f'font-family="sans-serif">\n<rect x="{-pad}" y="{-pad}" width="{w + 2 * pad:.0f}" height="{h + 2 * pad:.0f}" fill="#fff"/>\n'
            + "\n".join(body) + "\n</svg>")


def module_svg(mod, Wm):
    Wc, Hc = Wm * 100, mod["height"] * 100
    body = [f'<rect x="0" y="0" width="{Wc:.1f}" height="{Hc:.1f}" fill="none" stroke="{STROKE}" stroke-width="1.4"/>']
    body += draw_elems(mod["elements"], Hc)
    if mod.get("unit"):
        u = mod["unit"]["width"] * 100
        for k in range(1, mod["unit"]["repeat_x"]):
            body.append(f'<line x1="{k * u:.1f}" y1="0" x2="{k * u:.1f}" y2="{Hc:.1f}" stroke="#bbb" stroke-dasharray="6 4" stroke-width="0.8"/>')
    return svg_wrap(body, Wc, Hc)


def side_body(mod, Hc, oy, wall_x=0.0):
    s = [f'<line x1="{wall_x:.1f}" y1="{oy:.1f}" x2="{wall_x:.1f}" y2="{oy + Hc:.1f}" stroke="{STROKE}" stroke-width="1.4"/>']
    for e in mod["elements"]:
        if e["cls"] in DRAW_SKIP or ELEM.get(e["cls"], {}).get("kind") in ("sign",):
            continue
        d = e["depth"] * 100
        if abs(d) < 1:
            continue
        y = oy + Hc - (e["y"] + e["h"]) * 100
        h = e["h"] * 100
        if e["cls"] in ("awning", "canopy", "ledge"):
            h = min(h, 15)
        x0, x1 = (wall_x - d, wall_x) if d > 0 else (wall_x, wall_x - d)
        s.append(f'<rect x="{x0:.1f}" y="{y:.1f}" width="{x1 - x0:.1f}" height="{h:.1f}" fill="{FILL if d < 0 else "none"}" '
                 f'stroke="{STROKE}" stroke-width="1.0" data-cls="{e["cls"]}"/>')
    return s


def building(photo, bid, d):
    st = json.load(open(os.path.join(d, "stack.json"), encoding="utf-8"))
    img = np.asarray(Image.open(os.path.join(d, "rect.jpg")).convert("RGB"))
    H, W = img.shape[:2]
    _, insts = load_instances(d)
    ppm = st["px_per_m"]
    a = ann_of(photo, bid)
    corner = None
    if a.get("corner_of"):
        # a corner's second face shares the main face's scale: same total height in metres
        ms = os.path.join(OUT, photo, a["corner_of"], "stack.json")
        if os.path.exists(ms):
            mst = json.load(open(ms, encoding="utf-8"))
            ppm = H / (mst["size"][1] / mst["px_per_m"])
        corner = {"main": a["corner_of"], "side": a["side"], "curved": a.get("curved_corner", False)}
    # Depth Pro metric scale replaces the 3.0 m floor assumption when the plane fit is clean and the result plausible
    CUR["dir"] = d
    scale_src = st["scale_source"]
    dj = os.path.join(d, "depth.json")
    if os.path.exists(dj):
        dd = json.load(open(dj, encoding="utf-8"))
        if dd["metric_ok"]:
            ppm_m = (dd["ppm_x"] + dd["ppm_y"]) / 2
            typ_px = [m["y1"] - m["y0"] for m in st["modules"] if m["role"] == "typical"]
            fh = (np.median(typ_px) / ppm_m) if typ_px else None
            if fh is None or 2.5 <= fh <= 4.5:
                ppm = ppm_m
                scale_src = f"Depth Pro metric (typical floor {fh:.2f} m)" if fh else "Depth Pro metric"
    Wm = round(W / ppm, 3)
    nx = int(XU.get(f"{photo}/{bid}", 1))
    mods, typ = st["modules"], st["typical_idx"]
    out_mods, done_typ = [], False
    for i, m in enumerate(mods):
        if i in typ:
            if done_typ:
                continue
            done_typ = True
            spans = [(mods[j]["y0"], mods[j]["y1"]) for j in typ]
            hmed = int(np.median([b - a for a, b in spans]))
            lists = []
            for a, b in spans:
                L = elems_in_span(img, insts, a, b, W, ppm, role="typical")
                k = hmed / (b - a)
                for e in L:
                    e["y"] = round(e["y"] * k, 3); e["h"] = round(e["h"] * k, 3)
                lists.append(L)
            elems = merge_repeats(lists, len(spans))
            tex = np.median(np.stack([cv2.resize(img[a:b], (W, hmed), interpolation=cv2.INTER_AREA) for a, b in spans]), axis=0).astype(np.uint8)
            mod = {"role": "typical", "repeat": len(spans), "height": round(hmed / ppm, 3), "src_px": spans}
        else:
            elems = elems_in_span(img, insts, m["y0"], m["y1"], W, ppm, base=(m["role"] == "base"), role=m["role"])
            tex = img[m["y0"]:m["y1"]]
            mod = {"role": m["role"], "repeat": 1, "height": round((m["y1"] - m["y0"]) / ppm, 3), "src_px": [(m["y0"], m["y1"])]}
        if nx > 1 and mod["role"] in ("typical", "top"):
            elems, unit = unitise(elems, Wm, nx)
            if unit:
                mod["unit"] = unit
                uw = W // nx
                tex = np.median(np.stack([tex[:, k * uw:(k + 1) * uw] for k in range(nx)]), axis=0).astype(np.uint8)
                tex = np.concatenate([tex] * nx, axis=1)
        mod["elements"] = elems
        k = len(out_mods)
        Image.fromarray(tex).save(os.path.join(d, f"module_{k}.jpg"), quality=88)
        mod["texture"] = f"module_{k}.jpg"
        open(os.path.join(d, f"module_{k}.svg"), "w", encoding="utf-8").write(module_svg(mod, Wm))
        open(os.path.join(d, f"module_{k}_side.svg"), "w", encoding="utf-8").write(
            svg_wrap(side_body(mod, mod["height"] * 100, 0), 150, mod["height"] * 100, pad=120))
        out_mods.append(mod)
    roof = None
    if st.get("roof_y") and st["roof_y"] > 10:
        ry = st["roof_y"]
        el = elems_in_span(img, insts, 0, ry, W, ppm, role="roof_add")
        # inside a roof addition, tall "awnings" are its shutters / sheet cladding, not projecting canopies
        el = [e for e in el if not (e["cls"] in ("awning", "canopy") and e["h"] > 0.4)]
        Image.fromarray(img[:ry]).save(os.path.join(d, "roof_add.jpg"), quality=88)
        roof = {"role": "roof_add", "height": round(ry / ppm, 3), "src_px": [(0, ry)], "elements": el, "texture": "roof_add.jpg",
                "setback_m": 0.3, "note": "頂加: 獨立模組, 不納入主排面統計"}
        open(os.path.join(d, "roof_add.svg"), "w", encoding="utf-8").write(module_svg(roof, Wm))
    # signage = attachments, one building-level layer (never part of repeated modules)
    signs = []
    openings_px = [i for i in insts if i["cls"] in ("grille", "window", "storefront", "door", "shutter")]
    for ins in sorted([i for i in insts if i["cls"] in ("sign", "letters")], key=lambda i: -i["score"]):
        x, y, w, h = ins["box"]
        # SAM 'shop signboard' also fires on wrought-iron grilles / windows: drop signs mostly covering one
        ov = max([max(0, min(x + w, o["box"][0] + o["box"][2]) - max(x, o["box"][0])) *
                  max(0, min(y + h, o["box"][1] + o["box"][3]) - max(y, o["box"][1])) for o in openings_px] + [0])
        if ov > 0.6 * w * h:
            continue
        e = {"cls": ins["cls"], "score": ins["score"], "x": round(x / ppm, 3), "y_top": round(y / ppm, 3),
             "w": round(w / ppm, 3), "h": round(h / ppm, 3)}
        if e["w"] < 0.2 or e["h"] < 0.1:
            continue
        if any(box_iou({"x": e["x"], "y": e["y_top"], "w": e["w"], "h": e["h"]},
                       {"x": s["x"], "y": s["y_top"], "w": s["w"], "h": s["h"]}) > 0.3 for s in signs):
            continue
        yc = (y + h / 2)
        e["pos"] = "頂" if (st.get("roof_y") and yc < st["roof_y"]) or any(
            m["role"] == "top" and m["y0"] <= yc < m["y1"] for m in mods) else ("底" if any(
            m["role"] == "base" and m["y0"] <= yc < m["y1"] for m in mods) else "中")
        signs.append(e)
    fac = {"photo": photo, "id": bid, "units": "m", "facade_width": Wm, "px_per_m": ppm, "scale_source": scale_src,
           "stack": out_mods, "roof_add": roof, "signs": signs, "x_units": nx, "same_as": st.get("same_as"),
           "corner": corner,
           "side_faces": [b["id"] for b in ANN.get(photo, {}).get("buildings", []) if b.get("corner_of") == bid],
           "photo_height_m": round(H / ppm, 3),
           "gn_hint": "base -> [lower] -> typical x repeat -> [upper] -> top ; roof_add optional (setback); fence separate"}
    jdump(fac, os.path.join(d, "facade.json"))
    elevation_svgs(fac, d)
    return fac


def elevation_svgs(fac, d):
    Wc = fac["facade_width"] * 100
    seq = []
    for m in fac["stack"]:
        seq += [m] * m["repeat"]
    Htot = sum(m["height"] for m in seq) * 100
    Hroof = fac["roof_add"]["height"] * 100 if fac["roof_add"] else 0
    body, side = [], []
    y = Hroof + Htot
    for m in seq:
        hc = m["height"] * 100
        y -= hc
        col = FENCEC if m["role"] == "fence" else STROKE
        body.append(f'<rect x="0" y="{y:.1f}" width="{Wc:.1f}" height="{hc:.1f}" fill="none" stroke="{col}" stroke-width="1.4"/>')
        body += draw_elems(m["elements"], hc, oy=y)
        lab = {"base": "base", "typical": "typical", "top": "top", "middle": "M", "fence": "圍牆"}.get(m["role"], m["role"])
        body.append(f'<text x="-110" y="{y + hc / 2:.0f}" font-size="22" fill="#666">{lab}</text>')
        side += side_body(m, hc, y)
    if fac["roof_add"]:
        r = fac["roof_add"]
        body.append(f'<rect x="0" y="0" width="{Wc:.1f}" height="{Hroof:.1f}" fill="none" stroke="#c03030" stroke-width="1.4" stroke-dasharray="8 5"/>')
        body += draw_elems(r["elements"], Hroof, oy=0)
        body.append(f'<text x="-110" y="{Hroof / 2:.0f}" font-size="22" fill="#c03030">頂加</text>')
        sb = r["setback_m"] * 100
        side.append(f'<rect x="{sb:.1f}" y="0" width="260" height="{Hroof:.1f}" fill="none" stroke="#c03030" stroke-width="1.2" stroke-dasharray="8 5"/>')
    side.append(f'<rect x="0" y="{Hroof:.0f}" width="600" height="{Htot:.0f}" fill="none" stroke="{STROKE}" stroke-width="1.4"/>')
    # measured section envelope (Depth Pro relief, 90th percentile per row) mapped onto the stacked height
    dj = os.path.join(d, "depth.json")
    if os.path.exists(dj):
        dd = json.load(open(dj, encoding="utf-8"))
        prof = dd["profile_out"]
        n = len(prof)
        Hs = Hroof + Htot
        pts = [(-max(-50, min(250, v * 100)), Hs * i / max(1, n - 1)) for i, v in enumerate(prof) if v is not None]
        if len(pts) > 5:
            side.append('<polyline points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) +
                        '" fill="none" stroke="#d04040" stroke-width="1.2" opacity="0.8"/>')
            side.append(f'<text x="-120" y="-30" font-size="16" fill="#d04040">紅線 = Depth Pro 實測外輪廓</text>')
    # signage layer: outline + top / middle / bottom rails, in photo position (scaled to the stacked height)
    Hphoto = fac["photo_height_m"] if fac.get("photo_height_m") else (Hroof + Htot) / 100
    k = (Hroof + Htot) / 100 / max(1e-6, Hphoto)
    for s in fac.get("signs", []):
        x, w = s["x"] * 100, s["w"] * 100
        y, h = s["y_top"] * 100 * k, s["h"] * 100 * k
        body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="none" stroke="{SIGNC}" stroke-width="1.6"/>')
        for t in (0.0, 0.5, 1.0):
            body.append(f'<line x1="{x:.1f}" y1="{y + h * t:.1f}" x2="{x + w:.1f}" y2="{y + h * t:.1f}" stroke="{SIGNC}" '
                        f'stroke-width="{1.6 if t != 0.5 else 0.8}"' + (' stroke-dasharray="4 3"' if t == 0.5 else "") + "/>")
        body.append(f'<text x="{x + 3:.1f}" y="{y - 4:.1f}" font-size="16" fill="{SIGNC}">招牌·{s["pos"]}</text>')
    open(os.path.join(d, "elevation.svg"), "w", encoding="utf-8").write(svg_wrap(body, Wc, Hroof + Htot, pad=130))
    open(os.path.join(d, "side.svg"), "w", encoding="utf-8").write(svg_wrap(side, 600, Hroof + Htot, pad=130))


if __name__ == "__main__":
    only = sys.argv[1:] or None
    for photo, bid, d in building_dirs(only):
        if not os.path.exists(os.path.join(d, "stack.json")):
            continue
        f = building(photo, bid, d)
        print(photo, bid, [(m["role"], m["repeat"], len(m["elements"])) for m in f["stack"]], "roof" if f["roof_add"] else "",
              f"x{f['x_units']}" if f["x_units"] > 1 else "", flush=True)



