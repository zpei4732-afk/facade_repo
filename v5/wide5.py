"""
v5 step 2a (note v5 section 3.1): un-cropped rectification.

The v2 quad is only used for the wall plane / vanishing points; the canvas is extended upward and to both sides
(at least 25 % or 4 m, up to the photo border), so parapet ornaments, roof additions, water tanks, fins and the
second face of a corner stay in the picture.

  python wide5.py [keys...]        (default: common4.M5 + corner-test set)
Writes v5/data/<photo>/<id>/rect_wide.jpg, wide.json (H_full_to_wide, extension sizes, rect box, valid mask)
"""
import os, sys, json
import numpy as np, cv2
from PIL import Image, ImageOps
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "v4"))
from common4 import *          # noqa

DATA5 = os.path.join(ROOT, "v5", "data")
MAXC = 5200                    # max canvas side (px)


def default_keys():
    return list(dict.fromkeys(M5 + CORNER_POS + CORNER_NEG))


def run(key):
    d2 = bdir2(key) if os.environ.get("FACADE_V5") != "1" else os.path.join(ROOT, "v2", "out", *key.split("/"))
    d5 = os.path.join(DATA5, *key.split("/")); os.makedirs(d5, exist_ok=True)
    R = jload(os.path.join(d2, "rect.json")); FA = jload(os.path.join(d2, "facade.json"))
    Wr, Hr = R["size"]; ppm = float(FA["px_per_m"])
    Hm = np.asarray(R["H_full_to_rect"], float)
    photo = key.split("/")[0]
    full = np.asarray(ImageOps.exif_transpose(Image.open(os.path.join(SRC, META[photo]["file"]))).convert("RGB"))
    Hf, Wf = full.shape[:2]
    ext_t = int(max(0.35 * Hr, 8.0 * ppm)); ext_s = int(max(0.25 * Wr, 4.0 * ppm)); ext_b = int(0.03 * Hr)
    # never further up than the photo's own top edge (beyond it the canvas is empty anyway)
    tops = cv2.perspectiveTransform(np.float64([[[0, 0]], [[Wf / 2, 0]], [[Wf - 1, 0]]]), Hm).reshape(-1, 2)
    wpos = (np.asarray(Hm)[2] @ np.array([[0, Wf / 2, Wf - 1], [0, 0, 0], [1, 1, 1]])) > 0
    if wpos.all():
        ext_t = int(min(ext_t, max(0.0, -tops[:, 1].min()) + 10))
    # the canvas must not reach the vanishing line of the plane (w <= 0 maps behind the camera)
    for _ in range(8):
        Wc, Hc = Wr + 2 * ext_s, Hr + ext_t + ext_b
        if max(Wc, Hc) <= MAXC:
            break
        ext_t, ext_s = int(ext_t * 0.8), int(ext_s * 0.8)
    T = np.array([[1, 0, ext_s], [0, 1, ext_t], [0, 0, 1.0]])
    Hw = T @ Hm
    Hinv = np.linalg.inv(Hw)
    uu, vv = np.meshgrid(np.arange(Wc, dtype=np.float32), np.arange(Hc, dtype=np.float32))
    q = np.stack([uu, vv, np.ones_like(uu)], -1) @ Hinv.T.astype(np.float32)
    w = q[..., 2]
    xs, ys = q[..., 0] / np.where(np.abs(w) < 1e-9, 1e-9, w), q[..., 1] / np.where(np.abs(w) < 1e-9, 1e-9, w)
    valid = (w > 1e-6) & (xs >= 0) & (ys >= 0) & (xs < Wf - 1) & (ys < Hf - 1)
    mx = np.where(valid, xs, -10).astype(np.float32); my = np.where(valid, ys, -10).astype(np.float32)
    wide = cv2.remap(full, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    wide[~valid] = 0
    Image.fromarray(wide).save(os.path.join(d5, "rect_wide.jpg"), quality=92)
    write_gray(os.path.join(d5, "wide_valid.png"), valid * 255)
    meta = {"key": key, "size": [Wc, Hc], "ext_t": ext_t, "ext_s": ext_s, "ext_b": ext_b,
            "rect_box": [ext_s, ext_t, Wr, Hr], "px_per_m": ppm, "H_full_to_wide": Hw.tolist(),
            "full_size": [Wf, Hf], "valid_frac": round(float(valid.mean()), 3)}
    jdump(meta, os.path.join(d5, "wide.json"))
    return meta


if __name__ == "__main__":
    for k in (sys.argv[1:] or default_keys()):
        try:
            m = run(k)
            print(k, m["size"], "ext t/s", m["ext_t"], m["ext_s"], "valid", m["valid_frac"], flush=True)
        except Exception as ex:
            import traceback; traceback.print_exc(); print("FAILED", k, ex)
