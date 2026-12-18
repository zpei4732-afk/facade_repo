"""Experiment: which bottom-band evidence matches the labelled B state?"""
import glob, os
from common4 import *
import analyze4 as A

TUNE = {"IMG_0688/B1", "IMG_0912/B2", "IMG_0815/B1", "IMG_0815/B1s", "IMG_0938/B1", "IMG_0944/B1", "IMG_0255/B1", "IMG_0816/B1"}
for f in sorted(glob.glob(os.path.join(HERE, "gt", "*.json"))):
    G = jload(f); k = G["key"]; d2 = bdir2(k)
    B = jload(os.path.join(OUT4, *k.split("/"), "building.json"))
    img = np.asarray(Image.open(os.path.join(d2, "rect.jpg"))); H, W = img.shape[:2]
    _, ins = load_instances(d2); M = A.class_masks(ins, W, H); M["_H"] = H
    bands = [b for b in B["bands_px"] if b["role"] != "A"]
    lo = max(bands, key=lambda b: b["y1"])
    a, b = lo["y0"], lo["y1"]
    occ = A.union(M, OCCL, H, W)[a:b].mean()
    fx = A.union(M, {"sign", "letters", "awning"}, H, W)[a:b].mean()
    shop = A.union(M, {"storefront", "shutter", "door"}, H, W)[a:b].mean()
    ppm = B["px_per_m"]; yh = B["evidence"]["horizon_y"]
    mh = [x["y1"] - x["y0"] for x in bands if x["role"] == "M" and not x["partial"]]
    fh = float(np.median(mh)) if mh else float(b - a)
    g = (yh + CAM_H * ppm) if yh is not None else None
    r1 = (g - a) / fh if g else float("nan")
    r2 = (yh - a) / (b - a) if yh is not None else float("nan")
    print(f"{'T' if k in TUNE else 'H'} {k:14s} GT {G['states']['B']:10s} pred {B['stack'][0]['state']:10s} occl {occ:.2f} "
          f"sign/awning {fx:.2f} shop {shop:.2f} band {(b - a) / ppm:.1f} m  (ground-top)/floor {r1:.2f}  horizon pos in band {r2:.2f}")
