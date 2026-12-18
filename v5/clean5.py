"""
v5 step 3 (note v5 section 3.2): the CLEAN facade as a first-class output. Run after analyze4 + levels5.

clean = only shell S + infill I. Removed: signs, letters, grilles, AC, pipes, awnings, railings, shutter boxes,
trees, vehicles, people, poles, wires, traffic signs, and anything > 0.4 m in front of the wall that is not one
of the depth-level structure blocks.
Fill order: 1 same spot on the other floors of the same module type, 2 the other bays of the same floor,
3 inpainting model.  LaMa is not installed (ComfyUI has no inpaint node / model): step 3 currently uses OpenCV
Telea and every such pixel is counted as "model" so the report can flag it; swap in LaMa via INPAINT=lama later.

Writes v5/out/<key>/clean.jpg, clean_src.png (0 photo, 1 copy, 2 model, 3 copy-other-bay), clean.json
(per module: share of photo / copy / model pixels; model > 30 % -> not used for palettes)
"""
import os, sys
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "v4"))
os.environ["FACADE_V5"] = "1"
from common4 import *          # noqa
import analyze4 as A

REMOVE = {"sign", "letters", "grille", "ac", "pipe", "awning", "railing", "shutter_box"} | OCCL
MODEL_MAX = 0.30


def inpaint_model(img, mask):
    """placeholder for LaMa: OpenCV Telea at reduced resolution for big holes (counted as 'model')"""
    h, w = mask.shape
    s = min(1.0, 900 / max(h, w))
    if s < 1:
        si = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        sm = cv2.resize(mask.astype(np.uint8), (int(w * s), int(h * s)), interpolation=cv2.INTER_NEAREST)
        r = cv2.inpaint(si, sm, 7, cv2.INPAINT_TELEA)
        r = cv2.resize(r, (w, h), interpolation=cv2.INTER_CUBIC)
        out = img.copy(); out[mask] = r[mask]
        return out
    return cv2.inpaint(img, mask.astype(np.uint8), 7, cv2.INPAINT_TELEA)


def run(key):
    d2, d4 = bdir2(key), os.path.join(OUT4, *key.split("/"))
    B = jload(os.path.join(d4, "building.json"))
    img = np.asarray(Image.open(os.path.join(d2, "rect.jpg")).convert("RGB")).copy()
    H, W = img.shape[:2]
    _, ins = load_instances(d2)
    M = A.class_masks(ins, W, H); M["_H"] = H
    ppm = B["px_per_m"]
    dirty = A.union(M, REMOVE, H, W)
    # on a roof addition SAM's 'awning' / 'railing' / 'grille' are the roof sheet and its guard rail: keep them
    a_rows = np.zeros(H, bool)
    for b in B["bands_px"]:
        if b["role"] == "A":
            a_rows[b["y0"]:b["y1"]] = True
    if a_rows.any():
        keep_a = A.union(M, REMOVE - {"awning", "railing", "grille"}, H, W)
        dirty[a_rows] = keep_a[a_rows]
    # depth: > 0.4 m in front of the wall and not a structure block
    L = np.load(os.path.join(d4, "levels.npz"))
    st = int(L["step"]); rel = L["relief"].astype(np.float32)
    near = cv2.resize((np.nan_to_num(rel, nan=0) > 0.4).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    struct = np.zeros((H, W), bool)
    for b in B["bands_px"]:
        mod = B["modules"].get(b.get("module") or "")
        if not mod:
            continue
        sy = (b["y1"] - b["y0"]) / max(1e-6, mod["h"] * ppm)
        for e in mod.get("depth_blocks", []) + [r for r in mod.get("relief", []) if r.get("measured")]:
            x0, x1 = int(e["x"] * ppm), int((e["x"] + e["w"]) * ppm)
            y1 = b["y1"] - int(e["y"] * ppm * sy); y0 = b["y1"] - int((e["y"] + e["h"]) * ppm * sy)
            struct[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = True
    struct |= A.union(M, S_RELIEF | {"water_tank", "roof_add"}, H, W)
    sky = A.union(M, {"sky"}, H, W)
    # overhead wires SAM misses: long, thin, slanted straight lines crossing the facade (a building edge is level/plumb)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    segs = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(g)[0]
    wires = np.zeros((H, W), np.uint8)
    if segs is not None:
        for x0, y0, x1, y1 in segs.reshape(-1, 4):
            L = np.hypot(x1 - x0, y1 - y0); a = abs(np.degrees(np.arctan2(y1 - y0, x1 - x0))) % 180
            a = min(a, 180 - a)
            if L > 0.18 * W and 4 < a < 80:
                cv2.line(wires, (int(x0), int(y0)), (int(x1), int(y1)), 1, max(3, int(0.03 * ppm)))
    dirty |= wires.astype(bool)
    # only on B / M floors: on T and A the near-the-camera things are the building's own overhangs / roofs
    bm_rows = np.zeros(H, bool)
    for b in B["bands_px"]:
        if b["role"] in ("B", "M"):
            bm_rows[b["y0"]:b["y1"]] = True
    dirty |= near & ~struct & ~sky & bm_rows[:, None]
    dirty = cv2.dilate(dirty.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~sky & (img.max(2) > 6)
    src = np.zeros((H, W), np.uint8)
    out = img.astype(np.float32)
    # 1. other floors of the same module (bottom-aligned resize), 2. other bays of the same floor
    by_mod = {}
    for b in B["bands_px"]:
        if b.get("module"):
            by_mod.setdefault(b["module"], []).append(b)
    for name, bl in by_mod.items():
        mod = B["modules"][name]
        bx = [int(round(v * ppm)) for v in (mod.get("bay_x0") or [])]
        for b in bl:
            h = b["y1"] - b["y0"]
            if h < 4:
                continue
            dm = dirty[b["y0"]:b["y1"]]
            if not dm.any():
                continue
            stack, oks, kinds = [], [], []
            for o in bl:
                if o is b:
                    continue
                stack.append(cv2.resize(img[o["y0"]:o["y1"]], (W, h), interpolation=cv2.INTER_AREA).astype(np.float32))
                oks.append(~cv2.resize(dirty[o["y0"]:o["y1"]].astype(np.uint8), (W, h), interpolation=cv2.INTER_NEAREST).astype(bool))
                kinds.append(1)
            if len(bx) > 1:
                base = img[b["y0"]:b["y1"]].astype(np.float32)
                for i in range(len(bx)):
                    for j in range(len(bx)):
                        if i != j:
                            dx = bx[i] - bx[j]
                            stack.append(np.stack([A.shift(base[..., c], dx, 0, np.nan) for c in range(3)], -1))
                            oks.append(A.shift((~dm).astype(np.float32), dx, 0, 0) > 0.5)
                            kinds.append(3)
            if not stack:
                continue
            S = np.stack(stack); O = np.stack(oks)
            med = np.nanmedian(np.where(O[..., None], S, np.nan), 0)
            okf = dm & np.isfinite(med).all(-1)
            # exposure match per hole: ring of photo pixels around it vs the copy there
            nl, lb = cv2.connectedComponents(okf.astype(np.uint8), 8)
            blk = out[b["y0"]:b["y1"]]
            for i in range(1, nl):
                comp = lb == i
                ring = cv2.dilate(comp.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool) & ~dm & np.isfinite(med).all(-1)
                off = (blk[ring].mean(0) - med[ring].mean(0)) if ring.sum() > 20 else 0
                blk[comp] = med[comp] + np.clip(off, -40, 40)
            first_floor = len([k for k in kinds if k == 1])
            from_floor = dm & (O[:first_floor].any(0) if first_floor else np.zeros_like(dm))
            ss = src[b["y0"]:b["y1"]]
            ss[okf & from_floor] = 1; ss[okf & ~from_floor] = 3
    left = dirty & (src == 0)
    if left.any():
        out = inpaint_model(np.clip(out, 0, 255).astype(np.uint8), left).astype(np.float32)
        src[left] = 2
    clean = np.clip(out, 0, 255).astype(np.uint8)
    Image.fromarray(clean).save(os.path.join(d4, "clean.jpg"), quality=92)
    write_gray(os.path.join(d4, "clean_src.png"), src)
    stats = {}
    for name, bl in by_mod.items():
        rows = np.zeros(H, bool)
        for b in bl:
            rows[b["y0"]:b["y1"]] = True
        s = src[rows]; v = img[rows].max(2) > 6
        n = max(1, v.sum())
        stats[name] = {"photo": round(float(((s == 0) & v).sum() / n), 3), "copy": round(float(((s == 1) | (s == 3))[v].sum() / n), 3),
                       "model": round(float(((s == 2) & v).sum() / n), 3)}
        stats[name]["palette_ok"] = stats[name]["model"] <= MODEL_MAX
    res = {"modules": stats, "removed_classes": sorted(REMOVE), "model": os.environ.get("INPAINT", "opencv-telea (LaMa pending)"),
           "removed_share": round(float(dirty[img.max(2) > 6].mean()), 3)}
    jdump(res, os.path.join(d4, "clean.json"))
    return res


if __name__ == "__main__":
    for k in (sys.argv[1:] or M5):
        try:
            r = run(k)
            print(k, "removed", r["removed_share"], {m: (v["copy"], v["model"]) for m, v in r["modules"].items()}, flush=True)
        except Exception as ex:
            import traceback; traceback.print_exc(); print("FAILED", k, ex)
