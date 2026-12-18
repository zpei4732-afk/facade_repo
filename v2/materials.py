"""
v2 step 5 - every wall material per module + colour statistics per element class.

Per module (incl. roof_add, kept separate):
  wall pixels = module ∩ valid ∖ (all element masks, dilated)
  12px patches -> features (L*/2, a*, b*, texture σL) -> KMeans -> merge (ΔE00 textiles<10 & similar texture)
  -> materials with share >= 4 %: mean colour, 3-colour palette, swatch, body/joint, tile period, Munsell
Element classes (instance pixels, after priority resolution):
  grille  -> thin-bar pixels only (black/white top-hat)      glass -> window interior minus bars/frame
  frame   -> outer ring of each window (aluminium frame)      shutter / door / storefront / awning / ac / sign / railing...
Writes materials.json + swatches (mat_<module>_<k>.png)
"""
import os, sys, json, math, warnings
import numpy as np, cv2
from PIL import Image
from sklearn.cluster import KMeans
import colour
from common import *

warnings.filterwarnings("ignore")
obs = colour.CCS_ILLUMINANTS["CIE 1931 2 Degree Standard Observer"]
W_D65, W_C = colour.xy_to_XYZ(obs["D65"]), colour.xy_to_XYZ(obs["C"])


def _to_munsell(rgb):
    xyY = colour.XYZ_to_xyY(colour.chromatic_adaptation(colour.sRGB_to_XYZ(np.clip(rgb, 0, 1)), W_D65, W_C))
    return colour.xyY_to_munsell_colour(xyY), xyY


def munsell(rgb_u8):
    """Munsell notation. Colours outside the renotation data (very light + saturated, e.g. #fcf791) are NOT returned
    as neutral any more (v5 note 7-D): chroma is reduced step by step (same L*, same hue angle) until the colour
    converts; the result is marked with '*' = nearest convertible colour."""
    rgb = np.asarray(rgb_u8, float) / 255.0
    try:
        return _to_munsell(rgb)[0]
    except Exception:
        pass
    lab = colour.XYZ_to_Lab(colour.sRGB_to_XYZ(rgb))
    C = math.hypot(lab[1], lab[2])
    if C >= 3:
        for k in np.linspace(0.95, 0.1, 18):
            l2 = np.array([lab[0], lab[1] * k, lab[2] * k])
            try:
                return _to_munsell(colour.XYZ_to_sRGB(colour.Lab_to_XYZ(l2)))[0] + "*"
            except Exception:
                continue
        for dl in (-2, -4, -6, -8):          # very light: also step the value down a little
            for k in np.linspace(0.9, 0.2, 8):
                l2 = np.array([lab[0] + dl, lab[1] * k, lab[2] * k])
                try:
                    return _to_munsell(colour.XYZ_to_sRGB(colour.Lab_to_XYZ(l2)))[0] + "*"
                except Exception:
                    continue
    try:
        xyY = colour.XYZ_to_xyY(colour.sRGB_to_XYZ(rgb))
        return f"N{float(colour.munsell_value(xyY[2] * 100)):.1f}"
    except Exception:
        return "N0"


def de00(a, b, textiles=False):
    return float(colour.delta_E(np.asarray(a), np.asarray(b), method="CIE 2000", textiles=textiles))


def colour_entry(lab, share=None):
    rgb = lab_to_rgb(lab)[0]
    e = {"hex": hexc(rgb), "lab": [round(float(v), 1) for v in lab], "chroma": round(float(math.hypot(lab[1], lab[2])), 1),
         "munsell": munsell(rgb)}
    if share is not None:
        e["share"] = round(float(share), 3)
    return e


def kmeans_palette(lab_px, k=3):
    if len(lab_px) < 30:
        return []
    if len(lab_px) > 20000:
        lab_px = lab_px[np.random.default_rng(0).choice(len(lab_px), 20000, replace=False)]
    k = min(k, max(1, len(lab_px) // 40))
    km = KMeans(n_clusters=k, n_init=3, random_state=0).fit(lab_px)
    sh = np.bincount(km.labels_, minlength=k) / len(lab_px)
    return [colour_entry(km.cluster_centers_[i], sh[i]) for i in np.argsort(sh)[::-1]]


def period(gray_sw):
    g = gray_sw.astype(np.float32)
    if min(g.shape) < 24:
        return None, None
    g = g - cv2.GaussianBlur(g, (0, 0), max(2, min(g.shape) / 6))
    win = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
    G = np.fft.fft2(g * win)
    ac = np.real(np.fft.ifft2(np.abs(G) ** 2)); ac /= ac[0, 0] + 1e-9

    def pk(p):
        p = p[1:]
        z = np.where(p < 0)[0]
        if not len(z):
            return None
        seg = p[z[0]:len(p) * 2 // 3]
        if len(seg) < 3:
            return None
        i = int(np.argmax(seg))
        return int(z[0] + i + 1) if seg[i] > 0.12 else None
    return pk(ac[0, :g.shape[1] // 2]), pk(ac[:g.shape[0] // 2, 0])


def module_materials(img, lab_img, wallmask, ppm, tag, d):
    """Every wall material of the module; shadowed parts are merged into their lit material and excluded from colour."""
    from shapes import material_map
    H, W = wallmask.shape
    lm, groups, _ = material_map(img, wallmask, P=12, kmax=7)
    if not groups:
        return []
    tot = sum(g["n"] for g in groups)
    mats = []
    for gi, g in enumerate(groups):
        share = g["n"] / tot
        if share < 0.04:
            continue
        sel = (lm == gi) & wallmask
        lit = sel & ~material_map.shadow                  # drop shadow sub-cluster pixels from the colour statistics
        if lit.sum() < 50:
            lit = sel
        cm = lit.astype(np.uint8)
        px = lab_img[lit]
        mean = px.mean(0)
        # swatch: largest inscribed square of this material
        dt = cv2.distanceTransform(cv2.morphologyEx(cm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.DIST_L2, 5)
        yy, xx = np.unravel_index(np.argmax(dt), dt.shape)
        rr = int(min(dt[yy, xx] * 0.7, 140))
        sw = img[max(0, yy - rr):yy + rr, max(0, xx - rr):xx + rr]
        swp = f"mat_{tag}_{len(mats)}.png"
        if sw.size:
            Image.fromarray(sw).save(os.path.join(d, swp))
        bj = kmeans_palette(rgb_to_lab(sw.reshape(-1, 3)), 2) if sw.size else []
        px_, py_ = period(cv2.cvtColor(sw, cv2.COLOR_RGB2GRAY)) if sw.size else (None, None)
        mm = lambda p: None if p is None else int(round(p / ppm * 1000))
        mats.append({"mean": colour_entry(mean), "share": round(share, 3), "palette": kmeans_palette(px, 3),
                     "body_joint": bj, "texture_sigmaL": round(float(px[:, 0].std()), 1),
                     "period_mm": [mm(px_), mm(py_)], "swatch": swp, "shadow_merged": g["shadow_merged"],
                     "shadow_share": round(float(1 - lit.sum() / max(1, sel.sum())), 3)})
    return mats


def element_colours(img, lab_img, insts, W, H, owner_of):
    """Colour per element instance, with special handling for grilles / glass / frames."""
    out = []
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    claimed = np.zeros((H, W), bool)
    grille_all = np.zeros((H, W), bool)
    by_cls = {}
    for ins in insts:
        by_cls.setdefault(ins["cls"], []).append(ins)
    for c in PRIORITY:
        for ins in sorted(by_cls.get(c, []), key=lambda i: -i["score"]):
            if ELEM[c]["kind"] == "occluder":
                claimed |= paste(ins, W, H)
                continue
            m = paste(ins, W, H)
            own = m & ~claimed
            if own.sum() < 200 or own.sum() < 0.4 * m.sum():  # duplicate / fragment of an element already measured
                continue
            x, y, w, h = ins["box"]
            role = owner_of(y + h / 2)
            res = {"cls": c, "module": role, "score": ins["score"], "box": ins["box"]}
            if c == "grille":
                k = max(5, int(min(w, h) * 0.02) | 1)
                ker = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
                th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, ker).astype(np.float32)
                bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, ker).astype(np.float32)
                resp = np.maximum(th, bh)
                rr = resp[own]
                bars = own & (resp > np.percentile(rr, 75))
                grille_all |= bars
                res["main"] = kmeans_palette(lab_img[bars], 2)
            elif c == "window":
                er = cv2.erode(own.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
                ring = own & ~cv2.erode(own.astype(np.uint8), np.ones((max(5, int(0.05 * min(w, h))),) * 2, np.uint8)).astype(bool)
                glass = er & ~grille_all
                res["main"] = kmeans_palette(lab_img[glass], 3)
                fr = {"cls": "frame_alu", "module": role, "score": ins["score"], "box": ins["box"],
                      "main": kmeans_palette(lab_img[ring & ~grille_all], 2)}
                if fr["main"]:
                    out.append(fr)
                res["cls"] = "glass"
            else:
                res["main"] = kmeans_palette(lab_img[own], 2)
            if res.get("main"):
                out.append(res)
            claimed |= m
    return out


def building(photo, bid, d):
    fac = json.load(open(os.path.join(d, "facade.json"), encoding="utf-8"))
    st = json.load(open(os.path.join(d, "stack.json"), encoding="utf-8"))
    img = np.asarray(Image.open(os.path.join(d, "rect.jpg")).convert("RGB"))
    H, W = img.shape[:2]
    lab_img = rgb_to_lab(img.reshape(-1, 3)).reshape(H, W, 3)
    _, insts = load_instances(d)
    valid = img.max(2) > 6
    # background (sky / far buildings) from Depth Pro: much farther than the facade wall
    dp = os.path.join(d, "depth_rect.npz")
    if os.path.exists(dp):
        Zr = np.load(dp)["depth"].astype(np.float32)
        Zr = cv2.resize(Zr, (W, H), interpolation=cv2.INTER_NEAREST)
        zmed = np.nanmedian(Zr[valid & np.isfinite(Zr)]) if np.isfinite(Zr).any() else None
        if zmed:
            valid &= ~(np.isfinite(Zr) & (Zr > 1.5 * zmed))
    elem = np.zeros((H, W), bool)
    elem_noroof = np.zeros((H, W), bool)
    for ins in insts:
        # wall-relief elements (fins, pilasters, ledges, planters, balcony walls ...) are made of wall material
        if ELEM.get(ins["cls"], {}).get("kind") in ("relief",) or ins["cls"] in ("column", "frame", "block"):
            continue
        pm = paste(ins, W, H)
        elem |= pm
        if ins["cls"] not in ("roof_add", "shutter", "awning", "window"):
            elem_noroof |= pm
    dil = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    wall = valid & ~dil(elem) & (lab_img[..., 0] > 15)
    # inside a roof addition the corrugated sheet / shutters ARE its cladding materials
    wall_roof = valid & ~dil(elem_noroof) & (lab_img[..., 0] > 15)
    ppm = fac["px_per_m"]
    spans = [(m["role"], m["y0"], m["y1"]) for m in st["modules"]]
    if st["roof_y"]:
        spans.append(("roof_add", 0, st["roof_y"]))

    def owner_of(yc):
        for r, a, b in spans:
            if a <= yc < b:
                return r
        return "?"
    mods = []
    seen_typ = False
    for r, a, b in spans:
        if r == "typical":
            if seen_typ:
                continue
            seen_typ = True
            rows = np.zeros(H, bool)
            for m in st["modules"]:
                if m["role"] == "typical":
                    rows[m["y0"]:m["y1"]] = True
            wm = wall & rows[:, None]
        else:
            wm = np.zeros((H, W), bool)
            wm[a:b] = (wall_roof if r == "roof_add" else wall)[a:b]
        mats = module_materials(img, lab_img, wm, ppm, r, d)
        mods.append({"role": r, "wall_share": round(float(wm.sum() / max(1, (b - a) * W)), 3), "materials": mats})
    ec = element_colours(img, lab_img, insts, W, H, owner_of)
    # colour of every vector element (relief bands, piers, shutter rails/boxes, fences ...), sampled from its box
    vec = []
    ppm_f = fac["px_per_m"]
    allm = fac["stack"] + ([fac["roof_add"]] if fac.get("roof_add") else [])
    for m in allm:
        y0, y1 = m["src_px"][0]
        for e in m["elements"]:
            if e["cls"] in ("letters",):
                continue
            x0, x1 = int(e["x"] * ppm_f), int((e["x"] + e["w"]) * ppm_f)
            yy1 = int(y1 - e["y"] * ppm_f * (y1 - y0) / max(1e-6, m["height"] * ppm_f)); yy0 = int(yy1 - e["h"] * ppm_f * (y1 - y0) / max(1e-6, m["height"] * ppm_f))
            x0, x1, yy0, yy1 = max(0, x0), min(W, x1), max(0, yy0), min(H, yy1)
            if x1 - x0 < 4 or yy1 - yy0 < 4:
                continue
            sub = np.zeros((H, W), bool)
            sub[yy0:yy1, x0:x1] = True
            sub = cv2.erode(sub.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & valid
            pal = kmeans_palette(lab_img[sub], 2)
            if pal:
                vec.append({"cls": e["cls"], "module": m["role"], "shape": e.get("shape", "rect"), "w": e["w"], "h": e["h"],
                            "main": pal})
    res = {"photo": photo, "id": bid, "modules": mods, "elements": ec, "vector_elements": vec}
    jdump(res, os.path.join(d, "materials.json"))
    return res


if __name__ == "__main__":
    only = sys.argv[1:] or None
    for photo, bid, d in building_dirs(only):
        if not os.path.exists(os.path.join(d, "facade.json")):
            continue
        r = building(photo, bid, d)
        print(photo, bid, [(m["role"], len(m["materials"])) for m in r["modules"]], len(r["elements"]), "elem", flush=True)
