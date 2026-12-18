"""
v5 acceptance (note v5 section 2.5 / 9): GN depth vs the depth-level map.

  level_agree   share of compared cells where the GN depth falls in the same D level as the consensus level map
                (target >= 80 %; red in the report below)
  mandatory     structures >= 0.30 m in the level map (balconies, canopies, set-backs) that the GN model has
                (same sign, >= 50 % of the structure's cells) -> found / total  (target 100 %)
Writes v5/out/<key>/score5.json + level_diff.png (green = same level, red = GN too far out, blue = GN too far in)

  python score5.py [keys...]
"""
import os, sys, glob
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "v4"))
os.environ.setdefault("FACADE_V5", "1")
from common4 import *          # noqa

EDGES = [-0.06, 0.06, 0.20, 0.60]


def run(key):
    d4 = os.path.join(OUT4, *key.split("/"))
    G = np.load(os.path.join(d4, "gn_grid.npz"))
    gd, step, x0, zmax = G["depth"], float(G["step"]), float(G["x0"]), float(G["zmax"])
    B = jload(os.path.join(d4, "building.json"))
    L = np.load(os.path.join(d4, "levels.npz"))
    lq, rel, st = L["level_stack"], L["relief"].astype(np.float32), int(L["step"])
    ppm = B["px_per_m"]
    modelled = [b for b in B["bands_px"] if b["module"] and b["role"] != "A"]
    if not modelled:
        return None
    ybot = max(b["y1"] for b in modelled); ytop = min(b["y0"] for b in modelled)
    nz, nx = gd.shape
    zc = zmax - (np.arange(nz) + 0.5) * step
    xc = x0 + (np.arange(nx) + 0.5) * step
    py = ((ybot - zc * ppm) / st).astype(int); px = ((xc * ppm) / st).astype(int)
    oky = (py >= ytop / st) & (py < lq.shape[0]); okx = (px >= 0) & (px < lq.shape[1])
    PX, PY = np.meshgrid(px.clip(0, lq.shape[1] - 1), py.clip(0, lq.shape[0] - 1))
    inside = oky[:, None] & okx[None, :]
    ref = lq[PY, PX]
    gq = np.digitize(np.nan_to_num(gd, nan=0.0), EDGES)
    valid = inside & (ref >= 0) & np.isfinite(gd)
    # shell only: glass / doors / shutters are infill (their few-cm inset is below what Depth Pro resolves)
    import analyze4 as A4
    from PIL import Image as _I
    Wp, Hp = _I.open(os.path.join(bdir2(key), "rect.jpg")).size
    _, ins = load_instances(bdir2(key))
    Mk = A4.class_masks(ins, Wp, Hp)
    opn = A4.union(Mk, OPENING_CLS, Hp, Wp)
    valid &= ~opn[(PY * st).clip(0, Hp - 1), (PX * st).clip(0, Wp - 1)]
    # same level, or within 6 cm of the consensus relief (a level edge inside the depth noise is not a disagreement)
    rs = L["relief_stack"].astype(np.float32)[PY, PX] if "relief_stack" in L.files else np.full(ref.shape, np.nan)
    dj = os.path.join(bdir2(key), "depth.json")
    # tolerance = the facade's wall-depth noise, 6-20 cm (a sign-covered facade can report 0.7 m: capped)
    tol = min(0.20, max(0.06, float(jload(dj).get("wall_noise_sigma_m") or 0.06))) if os.path.exists(dj) else 0.06
    tol = min(0.20, max(tol, 2.0 * float((B.get("levels") or {}).get("noise_m") or 0)))   # same 2-sigma as levels5
    same = (gq == ref) | (np.abs(np.nan_to_num(gd, nan=9) - np.nan_to_num(rs, nan=-9)) < tol)
    agree = float(same[valid].mean()) if valid.sum() else None
    strict = float((gq[valid] == ref[valid]).mean()) if valid.sum() else None
    # mandatory structures (>= 0.3 m) on the consensus relief
    cons = np.full(lq.shape, np.nan, np.float32)
    for name, mod in B["modules"].items():
        pass
    stacked_rel = rel  # per-pixel relief; mandatory test uses the consensus levels D+2/D+3 and D-1 with |relief| >= 0.3
    found, total, miss = 0, 0, []
    for sgn in (1, -1):
        m = ((lq >= 3) if sgn > 0 else (lq == 0)) & (sgn * np.nan_to_num(stacked_rel, nan=0) >= 0.3)
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lb, stt, _ = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n):
            x, y, w, h, a = stt[i]
            if a * (st / ppm) ** 2 < 0.15:
                continue
            comp = lb == i
            cells = comp[PY, PX] & inside
            if cells.sum() < 4:
                continue
            total += 1
            hitc = (sgn * np.nan_to_num(gd, nan=0.0)[cells] >= 0.15).mean()
            if hitc >= 0.5:
                found += 1
            else:
                miss.append({"x_m": round(x * st / ppm, 2), "y_m": round((ybot - (y + h) * st) / ppm, 2),
                             "w_m": round(w * st / ppm, 2), "h_m": round(h * st / ppm, 2), "sign": sgn})
    diff = np.full((nz, nx, 3), 235, np.uint8)
    diff[valid & same] = (60, 170, 90)
    diff[valid & ~same & (gq > ref)] = (210, 60, 50)
    diff[valid & ~same & (gq < ref)] = (50, 100, 200)
    Image.fromarray(cv2.resize(diff, (nx * 4, nz * 4), interpolation=cv2.INTER_NEAREST)).save(os.path.join(d4, "level_diff.png"))
    r = {"level_agree": None if agree is None else round(agree, 3), "level_agree_strict": None if strict is None else round(strict, 3),
         "compared_cells": int(valid.sum()), "tolerance_m": round(tol, 3),
         "mandatory_found": found, "mandatory_total": total, "mandatory_missing": miss,
         "pass": bool(agree is not None and agree >= 0.8 and found == total),
         "grid": {"x0": x0, "zmax": zmax, "step": step, "nx": int(nx), "nz": int(nz)}}
    jdump(r, os.path.join(d4, "score5.json"))
    return r


if __name__ == "__main__":
    keys = sys.argv[1:] or sorted(os.path.relpath(os.path.dirname(p), OUT4).replace(os.sep, "/") for p in glob.glob(os.path.join(OUT4, "*", "*", "gn_grid.npz")))
    for k in keys:
        try:
            print(k, run(k), flush=True)
        except Exception as ex:
            import traceback; traceback.print_exc(); print("FAILED", k, ex)
