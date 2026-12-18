"""
Acceptance 1 (doc v4 section 6/9): re-generate the original building with GN and score it against the photo.

  python score4.py   -> v4/score.json + out/<photo>/<id>/score.jpg

Photo side (rect frame, metres): SAM openings (+ grille boxes) minus occluders; Depth Pro relief (depth.npz).
GN side: gn_grid.npz written by gn_build.py (ray cast from the street every 5 cm: depth + material slot).
Alignment: GN z = 0 is the bottom of the lowest MODELLED band (partial / unobserved bands carry no geometry).
Metrics (no ground truth yet -> photo-derived proxies, not the doc's GT metrics):
  opening_iou      GN glass/infill vs SAM opening evidence
  struct_med_m     median |GN - Depth Pro| where Depth Pro relief >= 30 cm
  within10         share of compared pixels with |GN - Depth Pro| < 10 cm
  flat_*           the same for a flat wall (all 0): what the model adds over "no geometry"
"""
import os, glob
import numpy as np, cv2
from PIL import Image, ImageDraw
from common4 import *
import analyze4 as A


def main():
    res = {}
    for f in sorted(glob.glob(os.path.join(OUT4, "*", "*", "gn_grid.npz"))):
        d4 = os.path.dirname(f)
        key = os.path.relpath(d4, OUT4).replace(os.sep, "/")
        d2 = bdir2(key)
        B = jload(os.path.join(d4, "building.json"))
        G = np.load(f)
        gd, gs, step, x0, zmax = G["depth"], G["slot"], float(G["step"]), float(G["x0"]), float(G["zmax"])
        slots = [str(s) for s in G["slots"]]
        img = np.asarray(Image.open(os.path.join(d2, "rect.jpg")).convert("RGB"))
        H, W = img.shape[:2]
        ST = jload(os.path.join(d2, "stack.json"))
        ppm = float(jload(os.path.join(d2, "facade.json"))["px_per_m"])
        z = np.load(os.path.join(d4, "relief_detrended.npz")); rel = z["relief"].astype(np.float32); rs = int(z["step"])
        _, insts = load_instances(d2)
        M = A.class_masks(insts, W, H); M["_H"] = H
        # bottom of the lowest modelled band (in rect px)
        # GN stacks only the bands that carry a module, from the lowest one up
        modelled = [b for b in B["bands_px"] if b["module"] and b["role"] != "A"]
        ybot = max(b["y1"] for b in modelled) if modelled else H
        nz, nx = gd.shape
        # grid cell centres -> rect px
        zc = zmax - (np.arange(nz) + 0.5) * step
        xc = x0 + (np.arange(nx) + 0.5) * step
        py = (ybot - zc * ppm).astype(int)
        px = (xc * ppm).astype(int)
        okx = (px >= 0) & (px < W); oky = (py >= 0) & (py < H)
        PX, PY = np.meshgrid(px.clip(0, W - 1), py.clip(0, H - 1))
        inside = okx[None, :] & oky[:, None]
        occl = A.union(M, OCCL, H, W)[PY, PX]
        op_photo = A.union(M, OPENING_CLS | {"grille_box"}, H, W)[PY, PX]
        relp = rel[(PY // rs).clip(0, rel.shape[0] - 1), (PX // rs).clip(0, rel.shape[1] - 1)]
        hit = gs >= 0
        valid = inside & ~occl & hit & np.isfinite(relp) & (np.abs(relp) < 2.5)   # beyond 2.5 m: background / depth failure
        op_gn = np.isin(gs, [slots.index("glass"), slots.index("shutter"), slots.index("frame")])
        inter = (op_gn & op_photo & valid).sum(); uni = ((op_gn | op_photo) & valid).sum()
        iou = float(inter / max(1, uni))
        diff = np.abs(np.nan_to_num(gd) - relp)
        big = valid & (np.abs(relp) >= 0.3)
        r = {"opening_iou": round(iou, 3),
             "struct_px": int(big.sum()),
             "struct_med_m": round(float(np.median(diff[big])), 3) if big.sum() > 20 else None,
             "within10": round(float((diff[valid] < 0.10).mean()), 3) if valid.sum() else None,
             "flat_struct_med_m": round(float(np.median(np.abs(relp[big]))), 3) if big.sum() > 20 else None,
             "flat_within10": round(float((np.abs(relp[valid]) < 0.10).mean()), 3) if valid.sum() else None,
             "compared_px": int(valid.sum()), "coverage": round(float(valid.sum() / max(1, inside.sum())), 2)}
        # noise floor of the 'truth': plain wall (no SAM element at all) should read 0 after detrending
        el = A.union(M, set(ELEM) | {"grille_box"}, H, W)[PY, PX]
        wallv = valid & ~el
        r["truth_wall_within10"] = round(float((np.abs(relp[wallv]) < 0.10).mean()), 3) if wallv.sum() > 50 else None
        r["truth_wall_mad_m"] = round(float(1.4826 * np.median(np.abs(relp[wallv]))), 3) if wallv.sum() > 50 else None
        res[key] = r
        # overlay: photo crop of the modelled area + GN openings (cyan) + |diff| heat
        crop = np.zeros((nz, nx, 3), np.uint8)
        crop[inside] = img[PY[inside], PX[inside]]
        big_img = cv2.resize(crop, (nx * 6, nz * 6), interpolation=cv2.INTER_NEAREST)
        edge = cv2.Canny((op_gn * 255).astype(np.uint8), 50, 150)
        edge = cv2.resize(edge, (nx * 6, nz * 6), interpolation=cv2.INTER_NEAREST) > 0
        big_img[edge] = (0, 255, 255)
        dm = np.clip(diff / 0.5, 0, 1); dm[~valid] = 0
        heat = cv2.applyColorMap((dm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
        heat = cv2.resize(heat, (nx * 6, nz * 6), interpolation=cv2.INTER_NEAREST)
        out = np.concatenate([big_img, np.full((nz * 6, 10, 3), 255, np.uint8), heat], 1)
        im = Image.fromarray(out); ImageDraw.Draw(im).text((8, 8), f"IoU {r['opening_iou']}  struct {r['struct_med_m']}  w10 {r['within10']}", fill=(255, 255, 0))
        im.save(os.path.join(d4, "score.jpg"), quality=85)
        print(key, r, flush=True)
    jdump(res, os.path.join(HERE, "score.json"))


if __name__ == "__main__":
    main()
