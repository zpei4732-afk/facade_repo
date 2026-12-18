"""
Photo texture per module from the CLEAREST band (user 2026-12-01): the GN stack repeats that one module, so
B + M(clear) + M(unclear) + T becomes B + M(clear) x2 + T.

  python textures4.py [keys...]      (default: every v4/out/**/building.json)

Per module: candidate bands = bands_px with that module. Clarity = share of pixels NOT covered by things that are not
the building body (signs, letters, grilles, AC, pipes, awnings) or by occluders (trees, vehicles); partial bands lose.
Covered pixels of the chosen band are filled, in order:
  1. same spot on the other bands of that module (aligned by resizing; median of the clean ones)
  2. same spot in the other bays of the same band (identical horizontal units)
  3. small holes (< 0.25 m2): inpainting
  4. big holes: the band's wall colour; under a grille: the window glass colour (no bars, no smear)
Writes out/<photo>/<id>/tex_<module>.jpg and textures.json (chosen band, coverage before/after, fill sources).
"""
import os, sys, glob
import numpy as np, cv2
from PIL import Image
from common4 import *
import analyze4 as A

NOT_BODY = {"sign", "letters", "grille", "grille_box", "ac", "pipe", "awning"}
MAXPX = 2048


def module_bands(B, name):
    return [b for b in B["bands_px"] if b.get("module") == name]


def crop(img, b, W, size):
    return cv2.resize(img[b["y0"]:b["y1"], :W], size, interpolation=cv2.INTER_AREA)


def build(key):
    d2, d4 = bdir2(key), os.path.join(OUT4, *key.split("/"))
    B = jload(os.path.join(d4, "building.json"))
    img = np.asarray(Image.open(os.path.join(d2, "rect.jpg")).convert("RGB"))
    H, W = img.shape[:2]
    _, ins = load_instances(d2)
    M = A.class_masks(ins, W, H); M["_H"] = H
    dirty = A.union(M, NOT_BODY | OCCL, H, W)
    dirty = cv2.dilate(dirty.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    if os.path.exists(os.path.join(d4, "clean.jpg")):
        # v5: start from the clean facade; only model-filled pixels still count as 'covered'
        img = np.asarray(Image.open(os.path.join(d4, "clean.jpg")).convert("RGB"))
        dirty = read_gray(os.path.join(d4, "clean_src.png")) == 2
    grille = A.union(M, {"grille", "grille_box"}, H, W)
    wall = ~A.union(M, set(ELEM) | {"grille_box"}, H, W)
    ppm = B["px_per_m"]
    glass_hex = (B.get("material_slots") or {}).get("glass") or (B.get("material_scheme_raw") or {}).get("glass") or "#3d4a52"
    glass = np.array([int(glass_hex[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)
    meta = {}
    for name, m in B["modules"].items():
        bands = module_bands(B, name)
        if not bands:
            meta[name] = {"file": None, "note": "no photo band (default geometry): scheme colour"}
            continue
        hpx = max(8, int(round(m["h"] * ppm)))
        size = (W, hpx)
        cands = []
        for b in bands:
            cov = float(dirty[b["y0"]:b["y1"]].mean())
            cands.append((cov + (0.5 if b.get("partial") else 0.0), b, cov))
        cands.sort(key=lambda t: t[0])
        _, best, cov0 = cands[0]
        if cov0 > 0.6 and len(cands) == 1:
            meta[name] = {"file": None, "band": [best["y0"], best["y1"]], "covered_before": round(cov0, 3),
                          "note": "more than 60 % covered by trees / signs / fixtures and no other copy: scheme colour"}
            continue
        tex = crop(img, best, W, size).astype(np.float32)
        dm = cv2.resize(dirty[best["y0"]:best["y1"]].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        gm = cv2.resize(grille[best["y0"]:best["y1"]].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
        filled_from = {"other_floors": 0, "other_bays": 0, "inpaint": 0, "wall_colour": 0, "glass_colour": 0}
        # 1. other floors of the same module
        stack, okst = [], []
        for _, b, _ in cands[1:]:
            stack.append(crop(img, b, W, size).astype(np.float32))
            okst.append(~cv2.resize(dirty[b["y0"]:b["y1"]].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool))
        # 2. other bays of the chosen band (shift by the measured bay origins)
        bx = [int(round(v * ppm)) for v in (m.get("bay_x0") or [])]
        if len(bx) > 1:
            base = crop(img, best, W, size).astype(np.float32)
            bok = ~dm
            for i in range(len(bx)):
                for j in range(len(bx)):
                    if i == j:
                        continue
                    dx = bx[i] - bx[j]                # content of bay j moved onto bay i
                    stack.append(A.shift(base, dx, 0, np.nan) if base.ndim == 2 else np.stack([A.shift(base[..., c], dx, 0, np.nan) for c in range(3)], -1))
                    okst.append(A.shift(bok.astype(np.float32), dx, 0, 0) > 0.5)
        if stack:
            S = np.stack(stack); O = np.stack(okst)
            Sm = np.where(O[..., None], S, np.nan)
            med = np.nanmedian(Sm, 0)
            fill = dm & np.isfinite(med).all(-1)
            tex[fill] = med[fill]
            n_floor = len(cands) - 1
            from_floor = dm & (O[:n_floor].any(0) if n_floor else np.zeros_like(dm))
            filled_from["other_floors"] = int(from_floor.sum())
            filled_from["other_bays"] = int((fill & ~from_floor).sum())
            dm = dm & ~fill
        # 3./4. what is left
        if dm.any():
            nl, lab, st, _ = cv2.connectedComponentsWithStats(dm.astype(np.uint8), 8)
            wm = cv2.resize(wall[best["y0"]:best["y1"]].astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool) & ~dm
            wall_col = np.median(tex[wm], 0) if wm.sum() > 50 else np.median(tex.reshape(-1, 3), 0)
            small = np.zeros_like(dm)
            for i in range(1, nl):
                comp = lab == i
                if (comp & gm).sum() > 0.5 * comp.sum():
                    # a window behind a grille with no clean copy anywhere: keep the photo (a flat fill reads worse)
                    filled_from["kept_under_grille"] = filled_from.get("kept_under_grille", 0) + int(comp.sum())
                    continue
                if st[i, 4] / ppm ** 2 < 0.6:
                    small |= comp
                else:
                    # big hole: colour of the clean ring right around it (local match, not the band average)
                    ring = cv2.dilate(comp.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~dm
                    col = np.median(tex[ring], 0) if ring.sum() > 30 else wall_col
                    tex[comp] = col; filled_from["wall_colour"] += int(comp.sum())
            if small.any():
                t8 = np.clip(tex, 0, 255).astype(np.uint8)
                tex = cv2.inpaint(t8, small.astype(np.uint8), 5, cv2.INPAINT_TELEA).astype(np.float32)
                filled_from["inpaint"] = int(small.sum())
        out = np.clip(tex, 0, 255).astype(np.uint8)
        sc = min(1.0, MAXPX / max(out.shape[:2]))
        if sc < 1:
            out = cv2.resize(out, (int(out.shape[1] * sc), int(out.shape[0] * sc)), interpolation=cv2.INTER_AREA)
        fn = f"tex_{name}.jpg"
        Image.fromarray(out).save(os.path.join(d4, fn), quality=90)
        meta[name] = {"file": fn, "band": [best["y0"], best["y1"]], "candidates": len(cands),
                      "covered_before": round(cov0, 3), "filled_px": filled_from, "size_px": list(out.shape[1::-1])}
    jdump(meta, os.path.join(d4, "textures.json"))
    return meta


def main():
    keys = sys.argv[1:] or sorted(os.path.relpath(os.path.dirname(p), OUT4).replace(os.sep, "/")
                                  for p in glob.glob(os.path.join(OUT4, "*", "*", "building.json")))
    for k in keys:
        try:
            m = build(k)
            print(k, {n: (v.get("covered_before"), v.get("candidates")) for n, v in m.items()}, flush=True)
        except Exception as ex:
            import traceback; traceback.print_exc(); print("FAILED", k, ex)


if __name__ == "__main__":
    main()
