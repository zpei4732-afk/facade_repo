"""
v2 step 3 - facade stacking grammar (Geometry-Nodes oriented).

facade  =  base  +  [floor_k ...]  +  typical x n  +  [floor_k ...]  +  top        (main 排面)
roof_add (頂加) is detected separately and never enters the main stack.

Boundaries snap to the strongest material change / long horizontal line between opening bands.
Overrides: v2/stack_overrides.json  {"<photo>/<id>": {"cuts": [y_top_of_base, ... , y_facade_top], "roof_y": y|null,
                                                       "typical": [i0, i1]}}   (rect px, bottom-up cuts)
Writes stack.json + stack_overlay.jpg per building.
"""
import os, sys, json, math
import numpy as np, cv2
from PIL import Image
from common import *

FLOOR_M = 3.0
OVR = os.path.join(HERE, "stack_overrides.json")


def gsmooth(v, s):
    k = int(max(1, s * 3)) * 2 + 1
    return cv2.GaussianBlur(v.reshape(-1, 1).astype(np.float32), (1, k), s).ravel()


def row_scores(img, valid, elem_any):
    H, W = valid.shape
    lab = rgb_to_lab(cv2.GaussianBlur(img, (0, 0), 2).reshape(-1, 3)).reshape(H, W, 3)
    wall = valid & ~elem_any
    use = np.where(wall.sum(1, keepdims=True) > 0.15 * W, wall, valid)
    cnt = use.sum(1) + 1e-6
    M = (lab * use[..., None]).sum(1) / cnt[:, None]
    k = max(4, H // 120)
    step = np.zeros(H)
    for y in range(k, H - k):
        step[y] = np.linalg.norm(M[y - k:y].mean(0) - M[y:y + k].mean(0))
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    segs = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(g)[0]
    line = np.zeros(H)
    if segs is not None:
        for x1, y1, x2, y2 in segs.reshape(-1, 4):
            L = math.hypot(x2 - x1, y2 - y1)
            if L > 0.2 * W and abs(y2 - y1) < 0.03 * L:
                line[int(np.clip((y1 + y2) / 2, 0, H - 1))] += L / W
    line = gsmooth(line, 2)
    s = 1.5 * step / (np.percentile(step, 99) + 1e-6) + 0.7 * line / (np.percentile(line, 99.5) + 1e-6)
    return gsmooth(s, 1.5), M


def best_in(score, a, b):
    a, b = int(max(0, a)), int(min(len(score) - 1, b))
    if b <= a:
        return int((a + b) / 2)
    return a + int(np.argmax(score[a:b + 1]))


def runs(mask_1d, min_len, merge_gap):
    r, start = [], None
    for i, v in enumerate(np.r_[mask_1d, False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            r.append([start, i]); start = None
    merged = []
    for a, b in r:
        if merged and a - merged[-1][1] < merge_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [x for x in merged if x[1] - x[0] >= min_len]


def strip_feat(img, y0, y1):
    """Column profile of the floor strip (where windows / piers sit horizontally): robust to vertical offsets."""
    g = cv2.cvtColor(img[y0:y1], cv2.COLOR_RGB2GRAY).astype(np.float32)
    lab = cv2.cvtColor(img[y0:y1].astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    prof = np.r_[cv2.resize(g.mean(0)[None], (128, 1))[0], 0.5 * cv2.resize(gx.mean(0)[None], (128, 1))[0],
                 cv2.resize(lab[..., 1].mean(0)[None], (128, 1))[0], cv2.resize(lab[..., 2].mean(0)[None], (128, 1))[0]]
    prof -= prof.mean()
    return prof / (np.linalg.norm(prof) + 1e-6)


def analyse(photo, bid, d, ovr=None):
    img = np.asarray(Image.open(os.path.join(d, "rect.jpg")).convert("RGB"))
    H, W = img.shape[:2]
    size, insts = load_instances(d)
    valid = img.max(2) > 6
    masks = {}
    for ins in insts:
        masks.setdefault(ins["cls"], np.zeros((H, W), bool))
        masks[ins["cls"]] |= paste(ins, W, H)
    get = lambda c: masks.get(c, np.zeros((H, W), bool))
    elem_any = np.zeros((H, W), bool)
    for c, m in masks.items():
        if ELEM[c]["kind"] != "occluder":
            elem_any |= m
    score, rowlab = row_scores(img, valid, elem_any)
    vw = valid.sum(1) + 1e-6

    # ---- 1. roof addition (頂加) ----
    roof_y = None
    # a roof addition must start at the very top, span most of the width and be confidently detected
    R = np.zeros((H, W), bool)
    for ins in insts:
        x, y, w, h = ins["box"]
        if ins["cls"] == "roof_add" and ins["score"] >= 0.6 and y < 0.12 * H and w > 0.5 * W:
            R |= paste(ins, W, H)
    rfrac = (R & valid).sum(1) / vw
    run_rows = []
    for y in range(0, int(0.55 * H)):
        if rfrac[y] > 0.3:
            run_rows.append(y)
        elif run_rows and y - run_rows[-1] > 0.03 * H:
            break
    if len(run_rows) > 0.02 * H:
        yr = run_rows[-1]
        # SAM's roof-addition mask already delineates the addition; snap to the strongest line at its lower edge
        roof_y = best_in(score, yr - 0.02 * H, yr + 0.025 * H)
    # all automatic hits on the auto-cut towers were scaffolding / pitched roofs / photo crops; real roof additions
    # in this set are annotated in stack_overrides.json -> automatic roof_add disabled
    roof_y = None
    facade_top = roof_y if roof_y is not None else 0

    # ---- 2. opening bands -> floors ----
    O = np.zeros((H, W), bool)
    for c in OPENING_BAND:
        O |= get(c)
    occ = gsmooth((O & valid).sum(1) / vw, max(2, H / 300))
    occ[:facade_top] = 0
    bands = runs(occ > 0.12, min_len=0.02 * H, merge_gap=0.015 * H)
    if len(bands) > 1:  # a floor's window band is tall; thin bands are slots / ledges / transoms
        hmax = max(b - a for a, b in bands[:-1])
        bands = [b for b in bands[:-1] if b[1] - b[0] >= 0.35 * hmax] + [bands[-1]]
    cuts = []  # bottom-up y of boundaries, first = top of base
    if bands:
        gb = bands[-1]
        upper = bands[:-1][::-1]  # bottom-up
        prev = gb
        for bnd in upper:
            gap0, gap1 = bnd[1], prev[0]
            g = gap1 - gap0
            cuts.append(best_in(score, gap0 + 0.05 * g, gap1 - 0.02 * g))
            prev = bnd
        # top: keep the same offset (band top -> boundary) the lower floors show
        if len(cuts) >= 2:
            offs = [upper[i][0] - cuts[i + 1] for i in range(len(upper) - 1)]
            off = float(np.median(offs)) if offs else 0
            yt = int(upper[-1][0] - off) if upper else facade_top
            yt = best_in(score, yt - 0.015 * H, yt + 0.015 * H)
        else:
            top_band = upper[-1] if upper else gb
            yt = best_in(score, facade_top + 0.15 * (top_band[0] - facade_top), top_band[0] - 0.02 * H)
        if yt - facade_top > 0.025 * H:
            cuts.append(yt)
    method = "bands"
    # ---- 2b. periodic floors (equal-height modules, GN friendly) ----
    period = None
    upper_bands = bands[:-1] if bands else []
    if len(upper_bands) >= 2:
        spacing = float(np.median(np.diff([b[0] for b in upper_bands])))
        ya, yb = facade_top, bands[-1][0]  # facade top .. top of ground-floor openings
        seg = occ[ya:yb] - occ[ya:yb].mean()
        if seg.std() > 1e-3 and spacing > 0.05 * H:
            ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
            ac /= ac[0] + 1e-9
            lo, hi = int(0.7 * spacing), min(len(ac) - 1, int(1.4 * spacing))
            if hi > lo + 3:
                lag = lo + int(np.argmax(ac[lo:hi]))
                if ac[lag] > 0.2:
                    period = lag
    if period:
        P = period
        best_phi, best_v = 0, -1
        for phi in range(P):
            ys = np.arange(facade_top + phi, bands[-1][0] + int(0.3 * P), P)
            v = score[ys[ys < H]].sum() if len(ys) else 0
            if v > best_v:
                best_v, best_phi = v, phi
        ys = list(np.arange(facade_top + best_phi, bands[-1][0] + int(0.3 * P), P))
        pc = []
        for y in ys:
            if y <= facade_top + 0.15 * P:
                continue
            pc.append(best_in(score, y - 0.08 * P, y + 0.08 * P))
        if len(pc) >= 2:
            cuts = sorted(pc, reverse=True)
            method = f"periodic P={P}"
    if ovr and "spans" in ovr:
        # manual grammar: explicit top-down spans with roles
        sp = [[int(a), int(min(b, H)), r] for a, b, r in ovr["spans"] if a < H]
        roof = [s for s in sp if s[2] == "roof_add"]
        roof_y = roof[-1][1] if roof else None
        main = [s for s in sp if s[2] != "roof_add"][::-1]  # bottom-up
        mods = [{"role": r, "y0": a, "y1": b} for a, b, r in main]
        typ = [i for i, m in enumerate(mods) if m["role"] == "typical"]
        h_typ = np.median([mods[i]["y1"] - mods[i]["y0"] for i in typ]) if typ else None
        floors_n = max(1, sum(1 for m in mods if m["role"] in ("typical", "middle")))
        ppm = h_typ / FLOOR_M if h_typ else (sum(m["y1"] - m["y0"] for m in mods if m["role"] in ("middle",)) / floors_n / FLOOR_M
                                            if any(m["role"] == "middle" for m in mods) else H / max(1, len(mods)) / FLOOR_M)
        res = {"photo": photo, "id": bid, "size": [W, H], "method": "manual", "roof_y": roof_y,
               "facade_top": int(roof_y or 0), "cuts": [m["y0"] for m in mods][:-1], "modules": mods, "typical_idx": typ,
               "typical_repeat": len(typ), "px_per_m": round(float(ppm), 2),
               "scale_source": f"typical floor = {FLOOR_M} m" if typ else "assumed floor height", "bands": bands,
               "same_as": ovr.get("same_as")}
        jdump(res, os.path.join(d, "stack.json"))
        overlay(img, res, os.path.join(d, "stack_overlay.jpg"))
        return res
    if ovr:
        cuts = ovr.get("cuts", cuts)
        roof_y = ovr.get("roof_y", roof_y)
        facade_top = roof_y if roof_y is not None else 0
        method = "override"
    # auto-cut facades: snap to the Depth Pro slab/ledge edges found by depth_check.py
    dcp = os.path.join(HERE, "depth_check.json")
    if os.path.exists(dcp) and method != "override":
        dcj = json.load(open(dcp, encoding="utf-8")).get(f"{photo}/{bid}", {})
        snap = {c["cut"]: c["depth_edge"] for c in dcj.get("cuts", []) if c.get("snapped") and c.get("depth_edge")}
        if snap:
            cuts = [snap.get(c, c) for c in cuts]
            method += " +depth-snap"
    cuts = [c for c in cuts if facade_top + 5 < c < H - 5]
    cuts = sorted(set(cuts), reverse=True)  # bottom-up (large y first)
    edges = [H] + cuts + [facade_top]
    spans = [(edges[i + 1], edges[i]) for i in range(len(edges) - 1)]  # (y0, y1) bottom-up
    mods = []
    for i, (y0, y1) in enumerate(spans):
        role = "base" if i == 0 else ("top" if (i == len(spans) - 1 and len(spans) > 2) else "floor")
        mods.append({"role": role, "y0": int(y0), "y1": int(y1)})
    # ---- 3. typical grouping ----
    floors = [i for i, m in enumerate(mods) if m["role"] == "floor"]
    typ = []
    if ovr and "typical" in ovr:
        typ = list(range(ovr["typical"][0], ovr["typical"][1] + 1))
    elif len(floors) >= 2:
        hs = np.array([mods[i]["y1"] - mods[i]["y0"] for i in floors], float)
        feats = [strip_feat(img, mods[i]["y0"], mods[i]["y1"]) for i in floors]
        best = [floors[0]]
        cur = [floors[0]]
        for j in range(1, len(floors)):
            a, b = floors[j - 1], floors[j]
            sim = float((feats[j - 1] * feats[j]).sum())
            hh = abs(hs[j] - hs[j - 1]) / max(hs[j], hs[j - 1])
            if sim > 0.55 and hh < 0.22:
                cur.append(b)
            else:
                cur = [b]
            if len(cur) > len(best):
                best = list(cur)
        typ = best
    elif len(floors) == 1:
        typ = floors
    for i in typ:
        mods[i]["role"] = "typical"
    if not typ and len(mods) == 2:
        mods[1]["role"] = "top"
    h_typ = np.median([mods[i]["y1"] - mods[i]["y0"] for i in typ]) if typ else None
    ppm = h_typ / FLOOR_M if h_typ else H / max(1, len(mods)) / FLOOR_M
    for k, m in enumerate(mods):
        if m["role"] == "floor":
            m["role"] = f"floor_{k}"
    res = {"photo": photo, "id": bid, "size": [W, H], "method": method, "roof_y": roof_y, "facade_top": int(facade_top),
           "cuts": [int(c) for c in cuts], "modules": mods, "typical_idx": typ, "typical_repeat": len(typ),
           "px_per_m": round(float(ppm), 2), "scale_source": f"typical floor = {FLOOR_M} m" if typ else "assumed",
           "bands": bands}
    jdump(res, os.path.join(d, "stack.json"))
    overlay(img, res, os.path.join(d, "stack_overlay.jpg"))
    return res


COL = {"base": (255, 140, 30), "typical": (40, 170, 255), "top": (170, 90, 255), "middle": (60, 200, 90), "fence": (230, 60, 160)}


def overlay(img, res, path):
    im = img.copy()
    H, W = im.shape[:2]
    lw = max(2, W // 250)
    for m in res["modules"]:
        c = COL.get(m["role"], (60, 200, 90))
        ov = im[m["y0"]:m["y1"]].astype(np.float32)
        im[m["y0"]:m["y1"]] = (ov * 0.8 + np.array(c) * 0.2).astype(np.uint8)
        cv2.rectangle(im, (lw, m["y0"] + lw), (W - lw, m["y1"] - lw), c, lw)
        cv2.putText(im, m["role"], (10, m["y0"] + 40), cv2.FONT_HERSHEY_SIMPLEX, W / 900, c, lw)
    if res["roof_y"] is not None:
        im[:res["roof_y"]] = (im[:res["roof_y"]].astype(np.float32) * 0.5 + np.array([230, 60, 60]) * 0.5).astype(np.uint8)
        cv2.putText(im, "roof_add", (10, max(40, res["roof_y"] - 15)), cv2.FONT_HERSHEY_SIMPLEX, W / 900, (255, 255, 255), lw)
    # y ruler on the right edge (rect px) for manual QA / overrides
    fs = max(0.6, H / 1600)
    for y in range(0, H, 100):
        L = 40 if y % 500 == 0 else 18
        cv2.line(im, (W - L, y), (W, y), (255, 255, 0), max(1, lw // 2))
        if y % 200 == 0:
            cv2.putText(im, str(y), (W - 40 - int(70 * fs), y + 8), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 0), max(1, lw // 2) + 1)
    for c in res["cuts"]:
        cv2.putText(im, str(c), (W // 2, c - 6), cv2.FONT_HERSHEY_SIMPLEX, fs * 0.9, (255, 255, 255), max(1, lw // 2) + 1)
    Image.fromarray(im).save(path, quality=85)


if __name__ == "__main__":
    only = sys.argv[1:] or None
    ovrs = json.load(open(OVR, encoding="utf-8")) if os.path.exists(OVR) else {}
    for photo, bid, d in building_dirs(only):
        if not os.path.exists(os.path.join(d, "inst.json")):
            continue
        r = analyse(photo, bid, d, ovrs.get(f"{photo}/{bid}"))
        print(photo, bid, [m["role"] for m in r["modules"]], "roof" if r["roof_y"] is not None else "", r["px_per_m"], flush=True)
