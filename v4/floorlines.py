"""
Floor (slab) lines from the opening rows (doc v4 section 2/8 step 3), replacing the v2 cuts.

A floor line lies in the wall gap between one floor's window sills and the next floor's window heads,
at  sill + alpha * (head - sill)  (alpha learned on the TUNE labels only).
  python floorlines.py          -> tune alpha on TUNE, report TUNE and HELD-OUT error against v4/gt
"""
import os, glob
import numpy as np, cv2
from PIL import Image
from common4 import *
import analyze4 as A

TUNE = {"IMG_0688/B1", "IMG_0912/B2", "IMG_0815/B1", "IMG_0815/B1s", "IMG_0938/B1", "IMG_0944/B1", "IMG_0255/B1", "IMG_0816/B1"}
ROW_CLS = {"window", "arch", "door", "storefront", "shutter", "grille_box", "slot"}


def opening_rows(M, W, H, ppm, occ_min=0.12):
    """vertical intervals [(top, bottom)] where openings cover >= occ_min of the width (occluders ignored)"""
    occl = A.union(M, OCCL, H, W)
    op = A.union(M, ROW_CLS, H, W) & ~occl
    vis = np.maximum(1, (~occl).sum(1))
    prof = op.sum(1) / vis
    prof = cv2.GaussianBlur(prof.reshape(-1, 1).astype(np.float32), (1, 0), max(1.0, 0.03 * ppm)).ravel() if False else \
        np.convolve(prof, np.ones(max(3, int(0.06 * ppm))) / max(3, int(0.06 * ppm)), "same")
    on = prof >= occ_min
    rows, y = [], 0
    while y < H:
        if on[y]:
            s = y
            while y < H and on[y]:
                y += 1
            if (y - s) >= 0.35 * ppm:          # an opening row is at least 35 cm tall
                rows.append((s, y))
        y += 1
    # merge rows split by a mullion / transom gap < 25 cm
    out = []
    for r in rows:
        if out and r[0] - out[-1][1] < 0.25 * ppm:
            out[-1] = (out[-1][0], r[1])
        else:
            out.append(r)
    return out


def lines_from_rows(rows, alpha, ppm, min_gap=0.3):
    """one line per wall gap between consecutive opening rows (top -> bottom order)"""
    L = []
    for (t0, b0), (t1, b1) in zip(rows[:-1], rows[1:]):
        if t1 - b0 >= min_gap * ppm:
            L.append(int(b0 + alpha * (t1 - b0)))
    return L


def hybrid(cuts, gap_lines, ppm, H, offset_m=-0.23, snap_m=0.6, split_k=1.6):
    """v2 cuts decide WHICH floors exist; the wall gap between opening rows decides WHERE the slab is.
    cut -> nearest gap line within snap_m, else cut + offset;  a band > split_k x median floor gets its inner gap lines."""
    cuts = sorted(cuts)
    out = []
    for c in cuts:
        near = [g for g in gap_lines if abs(g - c) <= snap_m * ppm]
        out.append(min(near, key=lambda g: abs(g - c)) if near else int(c + offset_m * ppm))
    edges = [0] + out + [H]
    hs = np.diff(edges)
    fh = float(np.median(hs[1:-1])) if len(hs) > 2 else float(np.median(hs))
    extra = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a > split_k * fh:
            extra += [g for g in gap_lines if a + 0.8 * ppm < g < b - 0.8 * ppm]
    return sorted(set(out + extra))


def load(k):
    d2 = bdir2(k)
    B = jload(os.path.join(OUT4, *k.split("/"), "building.json"))
    img = np.asarray(Image.open(os.path.join(d2, "rect.jpg")).convert("RGB")); H, W = img.shape[:2]
    _, ins = load_instances(d2); M = A.class_masks(ins, W, H); M["_H"] = H
    return B, M, W, H


def err(gt, pred, ppm):
    return [min(abs(p - y) for p in pred) / ppm for y in gt] if pred else [9.9 for _ in gt]


def main():
    data = []
    for f in sorted(glob.glob(os.path.join(HERE, "gt", "*.json"))):
        G = jload(f); k = G["key"]
        B, M, W, H = load(k)
        ppm = B["px_per_m"]
        rows = opening_rows(M, W, H, ppm)
        data.append((k, G, rows, ppm, H, B))
    # GT lines that fall in a wall gap (the others: roof / parapet tops, partial bands) are what this method can place
    best = None
    for alpha in np.linspace(0.0, 1.0, 21):
        e = []
        for k, G, rows, ppm, H, B in data:
            if k in TUNE:
                e += err(G["floor_lines"], lines_from_rows(rows, alpha, ppm), ppm)
        m = float(np.median(e))
        if best is None or m < best[1]:
            best = (alpha, m)
    alpha = best[0]
    print(f"alpha (tuned on TUNE) = {alpha:.2f}")
    out = {}
    for k, G, rows, ppm, H, B in data:
        L = lines_from_rows(rows, alpha, ppm)
        cuts = sorted({b["y0"] for b in B["bands_px"]} | {b["y1"] for b in B["bands_px"]})
        cuts = [c for c in cuts if 5 < c < H - 5]
        Hy = hybrid(cuts, L, ppm, H)
        out[k] = {"rows": len(rows), "lines": L, "hybrid": Hy, "err_rows": float(np.median(err(G["floor_lines"], L, ppm))),
                  "err_v2cut": float(np.median(err(G["floor_lines"], cuts, ppm))),
                  "err_hybrid": float(np.median(err(G["floor_lines"], Hy, ppm))),
                  "missed": sum(1 for x in err(G["floor_lines"], Hy, ppm) if x > 0.5),
                  "extra": sum(1 for h in Hy if min(abs(h - y) for y in G["floor_lines"]) / ppm > 0.5) if G["floor_lines"] else 0}
    for grp, sel in (("TUNE", lambda k: k in TUNE), ("HELD-OUT", lambda k: k not in TUNE)):
        ks = [k for k in out if sel(k)]
        print(f"{grp:9s} n={len(ks)}  v2 cuts {np.median([out[k]['err_v2cut'] for k in ks]):.3f} m   rows {np.median([out[k]['err_rows'] for k in ks]):.3f} m   hybrid {np.median([out[k]['err_hybrid'] for k in ks]):.3f} m")
    for k, r in out.items():
        print(f"  {'T' if k in TUNE else 'H'} {k:14s} v2 {r['err_v2cut']:.2f}  rows {r['err_rows']:.2f}  hybrid {r['err_hybrid']:.2f}  GT lines >0.5 m off {r['missed']}  extra lines {r['extra']}")
    jdump({k: {"hybrid": r["hybrid"], "alpha": alpha} for k, r in out.items()}, os.path.join(HERE, "floorlines_gtset.json"))


if __name__ == "__main__":
    main()
