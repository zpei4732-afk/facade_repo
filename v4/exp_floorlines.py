"""Experiment: how should floor lines be placed? Compare candidates against GT on tune / held-out sets."""
import os, glob, json
import numpy as np, cv2
from PIL import Image
from common4 import *
import analyze4 as A

TUNE = {"IMG_0688/B1", "IMG_0912/B2", "IMG_0815/B1", "IMG_0815/B1s", "IMG_0938/B1", "IMG_0944/B1", "IMG_0255/B1", "IMG_0816/B1"}


def hprofile(img, M, W, H):
    """horizontal-structure profile: |d gray / dy| over the central 80 % of the width, F / occluders masked"""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 2)
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    hor = np.clip(gy - gx, 0, None)                       # horizontal edges only
    bad = A.union(M, F_CLS | OCCL | {"grille_box", "sign", "letters"}, H, W)
    hor[bad] = np.nan
    c = hor[:, int(0.1 * W):int(0.9 * W)]
    prof = np.nanmean(c, 1)
    return np.nan_to_num(cv2.GaussianBlur(prof.reshape(-1, 1), (1, 9), 3).ravel())


def main():
    rows = {"cut": [], "offset": [], "snap_img": [], "snap_depth": []}
    data = []
    for f in sorted(glob.glob(os.path.join(HERE, "gt", "*.json"))):
        G = jload(f); k = G["key"]
        d2 = bdir2(k)
        B = jload(os.path.join(OUT4, *k.split("/"), "building.json"))
        img = np.asarray(Image.open(os.path.join(d2, "rect.jpg")).convert("RGB")); H, W = img.shape[:2]
        _, ins = load_instances(d2); M = A.class_masks(ins, W, H); M["_H"] = H
        ppm = B["px_per_m"]
        cuts = sorted({b["y0"] for b in B["bands_px"]} | {b["y1"] for b in B["bands_px"]})
        cuts = [c for c in cuts if 5 < c < H - 5]
        prof = hprofile(img, M, W, H)
        z = np.load(os.path.join(OUT4, *k.split("/"), "relief_detrended.npz")); rel = z["relief"].astype(np.float32); st = int(z["step"])
        dprof = np.nan_to_num(np.nanmean(np.abs(np.diff(cv2.GaussianBlur(np.nan_to_num(rel), (0, 0), 1.5), axis=0, prepend=0))[:, rel.shape[1] // 10: -rel.shape[1] // 10], 1))
        data.append((k, G, cuts, prof, dprof, st, ppm, H))
    # learn a constant offset on TUNE only
    offs = []
    for k, G, cuts, prof, dprof, st, ppm, H in data:
        if k in TUNE:
            for y in G["floor_lines"]:
                if cuts:
                    c = min(cuts, key=lambda c: abs(c - y))
                    if abs(c - y) < 0.8 * ppm:
                        offs.append((y - c) / ppm)
    off = float(np.median(offs))
    print("learned offset (tune):", round(off, 3), "m from", len(offs), "lines")

    def err(G, pred, ppm):
        return [min(abs(p - y) for p in pred) / ppm for y in G["floor_lines"]] if pred else []
    res = {}
    for k, G, cuts, prof, dprof, st, ppm, H in data:
        win = int(0.5 * ppm)
        snap_i, snap_d = [], []
        for c in cuts:
            a, b = max(0, c - win), min(H, c + win)
            snap_i.append(a + int(np.argmax(prof[a:b])))
            a2, b2 = max(0, (c - win) // st), min(len(dprof), (c + win) // st)
            snap_d.append((a2 + int(np.argmax(dprof[a2:b2]))) * st if b2 > a2 else c)
        cand = {"cut": cuts, "offset": [c + off * ppm for c in cuts], "snap_img": snap_i, "snap_depth": snap_d}
        res[k] = {n: float(np.median(err(G, p, ppm))) for n, p in cand.items()}
    for grp, sel in (("TUNE", lambda k: k in TUNE), ("HELD-OUT", lambda k: k not in TUNE)):
        ks = [k for k in res if sel(k)]
        print(grp, len(ks), {n: round(float(np.median([res[k][n] for k in ks])), 3) for n in rows})
    for k in res:
        print("  ", k, {n: round(v, 2) for n, v in res[k].items()})


if __name__ == "__main__":
    main()
