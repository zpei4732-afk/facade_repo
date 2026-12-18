"""
Card-free colour correction: compare illuminant estimators by how well the SAME building agrees
across different photos (ΔE2000 of the typical-module material colours).

Estimators (on the whole original photo, linear sRGB, clipped/dark pixels removed):
  none | grey_world | shades_of_grey(p=6) | grey_edge(σ=2,p=6) | white_patch(p99) | facade_sog (rectified facade only)
Correction = von Kries diagonal in linear sRGB, luminance preserved.
Writes v2/out/_color_eval.json and per-photo illuminant estimates v2/out/_illum.json
"""
import os, json, math, glob
import numpy as np, cv2
from PIL import Image, ImageOps
import colour
from common import *

import sys as _s; _s.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import repo_config as cfg  # noqa: E402
SRC = cfg.PHOTOS
META = json.load(open(os.path.join(ROOT, "previews", "_meta.json"), encoding="utf-8"))
PAIRS = [("IMG_0763", "B1", "IMG_0765", "B1"), ("IMG_0780", "B2", "IMG_0781", "B1"), ("IMG_0937", "B1", "IMG_0940", "B1"),
         ("IMG_0937", "B2", "IMG_0940", "B2"), ("IMG_0688", "B2", "IMG_0689", "B1")]


def lin(x):
    x = np.asarray(x, np.float64)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def gam(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def estimators(rgb_u8):
    im = cv2.resize(rgb_u8, None, fx=800 / max(rgb_u8.shape[:2]), fy=800 / max(rgb_u8.shape[:2]), interpolation=cv2.INTER_AREA)
    L = lin(im / 255.0)
    ok = (im.max(2) < 250) & (im.max(2) > 12)
    px = L[ok]
    e = {"none": np.ones(3)}
    e["grey_world"] = px.mean(0)
    e["shades_of_grey"] = (px ** 6).mean(0) ** (1 / 6)
    g = cv2.GaussianBlur(L, (0, 0), 2)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0); gy = cv2.Sobel(g, cv2.CV_64F, 0, 1)
    mag = np.sqrt(gx ** 2 + gy ** 2)[ok]
    e["grey_edge"] = (mag ** 6).mean(0) ** (1 / 6)
    e["white_patch"] = np.percentile(px, 99, axis=0)
    return {k: v / (v @ [0.2126, 0.7152, 0.0722]) for k, v in e.items()}


def correct_hex(hx, ill):
    rgb = np.array([int(hx[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
    c = gam(lin(rgb) / ill)
    return rgb_to_lab([np.round(c * 255)])[0]


def main():
    illum = {}
    for key, m in META.items():
        img = np.array(ImageOps.exif_transpose(Image.open(os.path.join(SRC, m["file"]))).convert("RGB"))
        illum[key] = {k: v.tolist() for k, v in estimators(img).items()}
    for photo, bid, d in building_dirs():
        p = os.path.join(d, "rect.jpg")
        if os.path.exists(p):
            r = np.asarray(Image.open(p).convert("RGB"))
            v = estimators(r)["shades_of_grey"]
            illum.setdefault(f"{photo}/{bid}", {})["facade_sog"] = v.tolist()
    jdump(illum, os.path.join(OUT, "_illum.json"))
    methods = ["none", "grey_world", "shades_of_grey", "grey_edge", "white_patch", "facade_sog"]
    res = {m: [] for m in methods}
    for p1, b1, p2, b2 in PAIRS:
        A = json.load(open(os.path.join(OUT, p1, b1, "materials.json"), encoding="utf-8"))
        B = json.load(open(os.path.join(OUT, p2, b2, "materials.json"), encoding="utf-8"))
        for role in ("typical", "base", "top"):
            ma = next((m for m in A["modules"] if m["role"] == role), None)
            mb = next((m for m in B["modules"] if m["role"] == role), None)
            if not ma or not mb or not ma["materials"] or not mb["materials"]:
                continue
            for meth in methods:
                ia = np.array(illum[f"{p1}/{b1}"]["facade_sog"] if meth == "facade_sog" else illum[p1][meth])
                ib = np.array(illum[f"{p2}/{b2}"]["facade_sog"] if meth == "facade_sog" else illum[p2][meth])
                # share-weighted nearest-material ΔE (symmetric)
                def one(X, Y, ix, iy):
                    s = sum(t["share"] for t in X)
                    return sum(t["share"] * min(float(colour.delta_E(correct_hex(t["mean"]["hex"], ix), correct_hex(u["mean"]["hex"], iy), method="CIE 2000"))
                                                for u in Y) for t in X) / s
                dE = (one(ma["materials"], mb["materials"], ia, ib) + one(mb["materials"], ma["materials"], ib, ia)) / 2
                res[meth].append({"pair": f"{p1}/{b1}~{p2}/{b2}", "role": role, "dE": round(dE, 2)})
    summary = {m: {"mean_dE": round(float(np.mean([r["dE"] for r in v])), 2), "median_dE": round(float(np.median([r["dE"] for r in v])), 2),
                   "n": len(v), "detail": v} for m, v in res.items() if v}
    jdump(summary, os.path.join(OUT, "_color_eval.json"))
    for m, s in summary.items():
        print(f"{m:15s} mean ΔE {s['mean_dE']:5.2f}  median {s['median_dE']:5.2f}  n={s['n']}")


if __name__ == "__main__":
    main()
