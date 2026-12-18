"""
v5 step 8a (note v5 section 4.3): material SAMPLES instead of 12-px patch thumbnails.

Per module and material (materials.json, from the clean facade): pixels of that material = clean photo pixels
(not copied / inpainted), not an element, nearest to the material's mean colour. The largest clean rectangle
(<= 1.2 m, aspect <= 1.5) is cut again from the ORIGINAL full-resolution photo with the facade homography, so the
sample is fronto-parallel, metric and as sharp as the camera allows (>= 512 px when the photo has it).
A seamless tile is made from it (cross-faded half-shift; repeat = whole tile periods when the period is known).

  python samples5.py [keys...]   -> sample_<module>_<k>.jpg, tile_<module>_<k>.jpg, materials.json[...]["sample"]
"""
import os, sys
import numpy as np, cv2
from PIL import Image, ImageOps
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "v4"))
os.environ.setdefault("FACADE_V5", "1")
from common4 import *          # noqa
import analyze4 as A

_FULL = {}


def full_photo(photo):
    if photo not in _FULL:
        _FULL.clear()
        _FULL[photo] = np.asarray(ImageOps.exif_transpose(Image.open(os.path.join(SRC, META[photo]["file"]))).convert("RGB"))
    return _FULL[photo]


def max_rect(m):
    """largest all-True axis-aligned rectangle (histogram method) -> (x, y, w, h)"""
    h, w = m.shape
    hist = np.zeros(w, int)
    best = (0, 0, 0, 0, 0)
    for y in range(h):
        hist = np.where(m[y], hist + 1, 0)
        stack = []
        for x in range(w + 1):
            cur = hist[x] if x < w else 0
            start = x
            while stack and stack[-1][1] > cur:
                sx, sh = stack.pop()
                area = sh * (x - sx)
                if area > best[0]:
                    best = (area, sx, y - sh + 1, x - sx, sh)
                start = sx
            stack.append((start, cur))
    return best[1:]


def seamless(img):
    h, w = img.shape[:2]
    sh = np.roll(np.roll(img, h // 2, 0), w // 2, 1).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.minimum(np.minimum(xx, w - 1 - xx) / (w / 2), np.minimum(yy, h - 1 - yy) / (h / 2))
    a = np.clip(d * 2.5, 0, 1)[..., None]          # centre = original, borders = shifted copy (whose borders are seams-free)
    return (img.astype(np.float32) * a + sh * (1 - a)).astype(np.uint8)


def run(key):
    d2, d4 = bdir2(key), os.path.join(OUT4, *key.split("/"))
    B = jload(os.path.join(d4, "building.json")); MJ = jload(os.path.join(d4, "materials.json"))
    clean = np.asarray(Image.open(os.path.join(d4, "clean.jpg")).convert("RGB"))
    src = read_gray(os.path.join(d4, "clean_src.png"))
    H, W = clean.shape[:2]
    _, ins = load_instances(d2)
    M = A.class_masks(ins, W, H); M["_H"] = H
    el = A.union(M, {c for c in ELEM if ELEM[c].get("kind") != "relief" and c not in ("column", "frame", "block")}, H, W)
    el = cv2.dilate(el.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    lab = rgb_to_lab(clean.reshape(-1, 3)).reshape(H, W, 3)
    ok = (src == 0) & ~el & (clean.max(2) > 6)
    R = jload(os.path.join(d2, "rect.json"))
    Hm = np.asarray(R["H_full_to_rect"]); Hinv = np.linalg.inv(Hm)
    photo = key.split("/")[0]
    full = full_photo(photo)
    ppm = B["px_per_m"]
    q = 4
    n = 0
    for md in MJ["modules"]:
        rows = np.zeros(H, bool)
        for b in B["bands_px"]:
            if b.get("module") == md["role"]:
                rows[b["y0"]:b["y1"]] = True
        mats = md["materials"]
        if not mats or not rows.any():
            continue
        means = np.array([t["mean"]["lab"] for t in mats], np.float32)
        base = ok & rows[:, None]
        dist = np.stack([np.linalg.norm(lab - mu, axis=2) for mu in means])
        near = dist.argmin(0)
        for k, t in enumerate(mats):
            mm = base & (near == k) & (dist[k] < 15)
            mm = cv2.morphologyEx(mm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            sm = cv2.resize(mm, (W // q, H // q), interpolation=cv2.INTER_AREA) > 0.95
            if sm.sum() < 20:
                continue
            x, y, w, h = max_rect(sm)
            x, y, w, h = x * q, y * q, w * q, h * q
            lim = int(1.2 * ppm)
            w, h = min(w, lim, int(1.5 * h)), min(h, lim, int(1.5 * w))
            if min(w, h) < 0.2 * ppm:
                t["sample"] = None
                continue
            corners = np.float64([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
            fc = to_full(Hinv, corners)
            native = max(np.linalg.norm(fc[1] - fc[0]), np.linalg.norm(fc[2] - fc[1]))
            longest = int(np.clip(native, 256, 1024))
            sc = longest / max(w, h)
            nw, nh = int(round(w * sc)), int(round(h * sc))
            Tm = np.array([[sc, 0, -x * sc], [0, sc, -y * sc], [0, 0, 1.0]]) @ Hm
            patch = cv2.warpPerspective(full, Tm, (nw, nh), flags=cv2.INTER_AREA if native > longest else cv2.INTER_CUBIC)
            fn = f"sample_{md['role']}_{k}.jpg"
            Image.fromarray(patch).save(os.path.join(d4, fn), quality=92)
            side = min(nw, nh)
            tile = seamless(cv2.resize(patch[:side, :side], (512, 512), interpolation=cv2.INTER_AREA))
            tn = f"tile_{md['role']}_{k}.jpg"
            Image.fromarray(tile).save(os.path.join(d4, tn), quality=90)
            t["sample"] = {"file": fn, "tile": tn, "size_m": [round(w / ppm, 2), round(h / ppm, 2)], "px": [nw, nh],
                           "native_px_per_m": round(native / (max(w, h) / ppm), 0), "tile_m": round(side / sc / ppm, 2)}
            n += 1
    jdump(MJ, os.path.join(d4, "materials.json"))
    return n


if __name__ == "__main__":
    for k in (sys.argv[1:] or M5):
        try:
            print(k, run(k), "samples", flush=True)
        except Exception as ex:
            import traceback; traceback.print_exc(); print("FAILED", k, ex)
