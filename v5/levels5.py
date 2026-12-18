"""
v5 step 4 (note v5 section 2): depth first. Detrended Depth Pro -> five depth levels -> structure blocks;
SAM only names the blocks. Run after analyze4 (FACADE_V5=1).

  * see-through fixtures (grilles, railings): their pixels take the depth BEHIND them (component's 20th percentile)
  * signs / letters / awnings / AC / occluders: unknown (NaN), never structure
  * same-type floors are stacked (median) before quantising -> consensus level map per module
  * D+3 / D+2 / D+1 / D-1 connected regions = blocks; |depth| >= 0.3 m blocks are mandatory in 3D
  * openings take their measured recess from the map; module "relief" = depth blocks (+ SAM detail not covered)

Writes into v5/out/<key>/: building.json (modules[*].depth_blocks, relief, openings[*].depth), levels.npz,
levels.png (per-pixel levels), relief5.png (diverging, 0-centred, legend in report), levels_stack.png
"""
import os, sys, math
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "v4"))
os.environ["FACADE_V5"] = "1"
from common4 import *          # noqa
import analyze4 as A

LEVELS = ["D-1", "D0", "D+1", "D+2", "D+3"]
EDGES = [-0.06, 0.06, 0.20, 0.60]
LCOL = {"D-1": (49, 104, 176), "D0": (240, 240, 240), "D+1": (253, 205, 160), "D+2": (239, 130, 74), "D+3": (178, 34, 34)}
SEE_THROUGH = {"grille", "railing"}
UNKNOWN = {"sign", "letters", "awning", "ac", "pipe", "shutter_box"} | OCCL


def quant(r):
    q = np.digitize(r, EDGES)            # 0..4
    q = q.astype(np.int8)
    q[~np.isfinite(r)] = -1
    return q


def colour_levels(q):
    out = np.full(q.shape + (3,), 255, np.uint8)
    for i, nm in enumerate(LEVELS):
        out[q == i] = LCOL[nm]
    out[q < 0] = (200, 200, 200)
    return out


def diverging(r, lim=0.6):
    t = np.clip(np.nan_to_num(r, nan=0) / lim, -1, 1)
    out = np.zeros(r.shape + (3,), np.float32)
    pos, neg = t > 0, t <= 0
    # blue (recessed) - white (wall) - red (toward street)
    out[pos] = np.c_[np.full(pos.sum(), 1.0), 1 - 0.75 * t[pos], 1 - 0.8 * t[pos]]
    out[neg] = np.c_[1 + 0.8 * t[neg], 1 + 0.6 * t[neg], np.full(neg.sum(), 1.0)]
    o = (out * 255).astype(np.uint8)
    o[~np.isfinite(r)] = (190, 190, 190)
    return o


def name_block(lv, w, h, y, H, M_votes):
    """semantic guess from shape + level; SAM vote overrides when it covers the block"""
    if M_votes:
        # a SAM name only when its class goes the same way (a recess is never a 'pilaster')
        sgn = -1 if lv == "D-1" else 1
        ok = {c: v for c, v in M_votes.items() if np.sign(ELEM.get(c, {}).get("depth", 0) or 0.01) == sgn}
        if ok:
            best = max(ok, key=ok.get)
            if ok[best] > 0.35:
                return best
    if lv == "D-1":
        return "recess"
    if w >= 3 * h:
        if lv == "D+3":
            return "canopy" if y > 0.6 * H else "balcony_slab"
        return "ledge" if h < 0.35 else "balcony_wall"
    if h >= 3 * w:
        return "fin" if lv in ("D+2", "D+3") else "pilaster"
    return "balcony_wall" if lv in ("D+2", "D+3") else "panel"


def run(key):
    d2, d4 = bdir2(key), os.path.join(OUT4, *key.split("/"))
    B = jload(os.path.join(d4, "building.json"))
    img = np.asarray(Image.open(os.path.join(d2, "rect.jpg")).convert("RGB"))
    H, W = img.shape[:2]
    z = np.load(os.path.join(d4, "relief_detrended.npz")); rel = z["relief"].astype(np.float32); st = int(z["step"])
    _, insts = load_instances(d2)
    M = A.class_masks(insts, W, H); M["_H"] = H
    q = lambda m: cv2.resize(m.astype(np.uint8), (rel.shape[1], rel.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    r = rel.copy()
    unk = q(A.union(M, UNKNOWN | {"sky"}, H, W))
    r[unk] = np.nan
    r[np.abs(r) > 2.5] = np.nan
    # see-through: depth behind the grille / railing
    see = q(A.union(M, SEE_THROUGH, H, W))
    nl, lb = cv2.connectedComponents(see.astype(np.uint8), 8)
    for i in range(1, nl):
        cm = lb == i
        v = r[cm][np.isfinite(r[cm])]
        if len(v) > 10:
            r[cm] = np.minimum(np.nan_to_num(r[cm], nan=9), np.percentile(v, 20))
    r = cv2.medianBlur(np.nan_to_num(r, nan=-99).astype(np.float32), 3); r[r < -90] = np.nan
    ppm = B["px_per_m"]; cpm = ppm / st                     # relief cells per metre
    # a roof addition is its own volume: its set-back is where GN places it, not a recess inside it
    for b in B["bands_px"]:
        if b["role"] == "A" and b.get("module") in B["modules"]:
            a0, a1 = b["y0"] // st, max(b["y0"] // st + 1, b["y1"] // st)
            v = r[a0:a1][np.isfinite(r[a0:a1])]
            if len(v) > 50:
                sb = float(np.median(v))
                r[a0:a1] -= sb
                B["modules"][b["module"]]["setback_m"] = round(-sb, 2)
    qpix = quant(r)
    # this facade's residual wall noise (smooth monocular bending survives the detrend): a block must clear 2 sigma
    wallq = ~q(A.union(M, OPENING_CLS | F_CLS | OCCL | S_RELIEF | {"grille_box", "sky"}, H, W)) & np.isfinite(r)
    wv = r[wallq]
    noise = float(np.clip(1.4826 * np.median(np.abs(wv - np.median(wv))), 0.03, 0.25)) if len(wv) > 200 else 0.08
    min_dep = max(0.06, 2.0 * noise)
    # per module: stack its bands (bottom-aligned, resized to the module height) -> consensus
    bands = B["bands_px"]
    stacked = np.full_like(r, np.nan)
    mod_maps = {}
    for name, mod in B["modules"].items():
        bl = [b for b in bands if b.get("module") == name]
        if not bl:
            continue
        hc = max(4, int(round(mod["h"] * cpm)))
        crops = []
        for b in bl:
            a0, a1 = b["y0"] // st, max(b["y0"] // st + 2, b["y1"] // st)
            c = r[a0:a1]
            if c.shape[0] < 2:
                continue
            crops.append(cv2.resize(c, (c.shape[1], hc), interpolation=cv2.INTER_NEAREST))
        if not crops:
            continue
        cons = np.nanmedian(np.stack(crops), 0) if len(crops) > 1 else crops[0]
        mod_maps[name] = cons
        for b in bl:
            a0, a1 = b["y0"] // st, max(b["y0"] // st + 2, b["y1"] // st)
            stacked[a0:a1] = cv2.resize(cons, (cons.shape[1], a1 - a0), interpolation=cv2.INTER_NEAREST)
        # ---- blocks on the consensus map (module metres, origin bottom-left)
        qm = quant(cons)
        hmod, wmod = qm.shape
        k = max(1, int(round(0.10 * cpm)))
        blocks = []
        vote_cls = {c: cv2.resize(np.mean([cv2.resize(M[c][b["y0"]:b["y1"]].astype(np.float32), (wmod, hmod), interpolation=cv2.INTER_AREA)
                                           for b in bl], 0), (wmod, hmod)) for c in (S_RELIEF | {"water_tank"}) if c in M}
        for li in (0, 2, 3, 4):
            m = (qm == li).astype(np.uint8)
            if li == 2:
                m = (qm >= 2).astype(np.uint8) * (qm == 2)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
            n2, lb2, stt, _ = cv2.connectedComponentsWithStats(m, 8)
            for i in range(1, n2):
                x, y, w, h, a = stt[i]
                wm_, hm_ = w / cpm, h / cpm
                if min(wm_, hm_) < 0.15 or a / cpm ** 2 < 0.08:
                    continue
                if li == 2 and a / cpm ** 2 < 0.3:
                    continue                    # D+1 only when large (bands, frames are detail)
                comp = lb2 == i
                dv = cons[comp]; dv = dv[np.isfinite(dv)]
                if len(dv) < 5:
                    continue
                dmed = float(np.median(dv))
                if abs(dmed) < min_dep:
                    continue                    # inside the depth noise of this facade: not a structure
                lv = LEVELS[li]
                ym = (hmod - (y + h)) / cpm
                votes = {c: float(v[comp].mean()) for c, v in vote_cls.items()}
                blocks.append({"cls": name_block(lv, wm_, hm_, ym, mod["h"], votes), "x": round(x / cpm, 3), "y": round(ym, 3),
                               "w": round(wm_, 3), "h": round(hm_, 3), "depth": round(dmed, 3), "D": lv,
                               "fill": round(float(a / max(1, w * h)), 2), "measured": True, "src": "depth-level",
                               "support": 1.0, "mandatory": abs(dmed) >= 0.30})
        # openings: take the measured recess when the map has one
        for o in mod["openings"]:
            x0, x1 = int(o["x"] * cpm), int((o["x"] + o["w"]) * cpm)
            y1, y0 = hmod - int(o["y"] * cpm), hmod - int((o["y"] + o["h"]) * cpm)
            v = cons[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
            v = v[np.isfinite(v)]
            if len(v) > 10 and np.median(v) < -0.06:
                o["depth"] = round(float(np.median(v)), 3); o["D"] = d_level(o["depth"]); o["measured"] = True; o["src"] = "depth-level"
        # D-1 blocks inside an opening are that opening, not extra recesses
        def inside_open(bk):
            for o in mod["openings"]:
                ix = max(0, min(bk["x"] + bk["w"], o["x"] + o["w"]) - max(bk["x"], o["x"]))
                iy = max(0, min(bk["y"] + bk["h"], o["y"] + o["h"]) - max(bk["y"], o["y"]))
                if ix * iy > 0.5 * bk["w"] * bk["h"]:
                    return True
            return False
        blocks = [bk for bk in blocks if not (bk["D"] == "D-1" and inside_open(bk))]

        def open_cover(bk):
            s = 0.0
            for o in mod["openings"]:
                ix = max(0, min(bk["x"] + bk["w"], o["x"] + o["w"]) - max(bk["x"], o["x"]))
                iy = max(0, min(bk["y"] + bk["h"], o["y"] + o["h"]) - max(bk["y"], o["y"]))
                s += ix * iy
            return s / max(1e-9, bk["w"] * bk["h"])
        area = mod["w"] * mod["h"]
        keepb = []
        for bk in blocks:
            if bk["D"] != "D-1":
                horiz = bk["w"] >= 3 * bk["h"] and bk["h"] < 0.35            # slab / canopy edge
                parapet = bk["y"] < 0.4 and bk["h"] <= 1.4 and bk["w"] >= 1.5  # balcony wall in front of a door
                # any other protrusion in front of a window is the grille / AC that depth still sees, not shell
                if open_cover(bk) > 0.3 and not (horiz or parapet):
                    continue
                if bk["D"] == "D+1" and bk["w"] * bk["h"] > 0.4 * area:
                    continue            # whole-wall offset = detrend residual, not a structure
            keepb.append(bk)
        blocks = keepb
        # module geometry is per bay (unit): clip every block to each bay, convert to unit coordinates, dedupe
        bx0 = mod.get("bay_x0") or [k * mod["unit_w"] for k in range(mod["bays"])]
        uw = mod["unit_w"]
        unit = []
        for bk in blocks:
            for o in bx0:
                x0, x1 = max(bk["x"], o), min(bk["x"] + bk["w"], o + uw)
                if x1 - x0 < 0.15:
                    continue
                e = dict(bk); e["x"] = round(x0 - o, 3); e["w"] = round(x1 - x0, 3)
                unit.append(e)

        def iou(a, b):
            ix = max(0, min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"]))
            iy = max(0, min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"]))
            i = ix * iy
            return i / max(1e-9, a["w"] * a["h"] + b["w"] * b["h"] - i)
        ded = []
        for e in sorted(unit, key=lambda e: -e["w"] * e["h"]):
            same = [d for d in ded if d["D"] == e["D"] and iou(d, e) > 0.4]
            if same:
                same[0]["bays_seen"] = same[0].get("bays_seen", 1) + 1
            else:
                e["bays_seen"] = 1; ded.append(e)
        # in a multi-bay module keep what repeats (seen in >= half the bays) or is big (>= 0.3 m deep)
        nb_ = len(bx0)
        blocks = [e for e in ded if nb_ == 1 or e["bays_seen"] >= max(1, nb_ // 2) or e["mandatory"]]
        # a D+1 block covering most of a bay is the wall itself off by a few cm (detrend residual), not a structure
        blocks = [e for e in blocks if not (e["D"] == "D+1" and e["w"] * e["h"] > 0.4 * uw * mod["h"])]
        mod["depth_blocks"] = blocks

        def ov(a, b):
            ix = max(0, min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"]))
            iy = max(0, min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"]))
            return ix * iy / max(1e-9, min(a["w"] * a["h"], b["w"] * b["h"]))
        keep = [e for e in mod["relief"] if e.get("src") != "depth" and all(ov(e, bk) < 0.3 for bk in blocks)]
        mod["relief_v4"] = mod["relief"]
        mod["relief"] = blocks + keep
    # images
    big = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_NEAREST)
    Image.fromarray(big(colour_levels(qpix))).save(os.path.join(d4, "levels.png"))
    Image.fromarray(big(colour_levels(quant(stacked)))).save(os.path.join(d4, "levels_stack.png"))
    Image.fromarray(big(diverging(r))).save(os.path.join(d4, "relief5.png"))
    np.savez_compressed(os.path.join(d4, "levels.npz"), level=qpix, level_stack=quant(stacked), relief=r.astype(np.float16),
                        relief_stack=stacked.astype(np.float16), step=st)
    share = {LEVELS[i]: round(float((qpix == i).sum() / max(1, (qpix >= 0).sum())), 3) for i in range(5)}
    B["levels"] = {"share": share, "edges_m": EDGES, "noise_m": round(noise, 3), "min_block_depth_m": round(min_dep, 3), "see_through": sorted(SEE_THROUGH), "unknown": sorted(UNKNOWN)}
    jdump(B, os.path.join(d4, "building.json"))
    nb = {k: len(v.get("depth_blocks", [])) for k, v in B["modules"].items()}
    return share, nb


if __name__ == "__main__":
    for k in (sys.argv[1:] or M5):
        try:
            s, nb = run(k)
            print(k, s, "blocks", nb, flush=True)
        except Exception as ex:
            import traceback; traceback.print_exc(); print("FAILED", k, ex)
