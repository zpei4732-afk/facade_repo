"""v4 shared helpers: reuse v2 data (rect, SAM instances, Depth Pro relief, manual floor cuts)."""
import os, sys, json, math
import numpy as np, cv2
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
V2 = os.path.join(ROOT, "v2")
sys.path.insert(0, V2)
from common import ELEM, load_instances, paste, rgb_to_lab, lab_to_rgb, hexc, jdump, decode  # noqa: E402
from shapes import fit_shape  # noqa: E402

OUT2 = os.path.join(V2, "out")
OUT4 = os.path.join(HERE, "out")
V5 = os.path.join(ROOT, "v5")
if os.environ.get("FACADE_V5") == "1":
    # v5: staged inputs (wide, uncropped frame; same file names as v2) and v5 outputs
    OUT2 = os.path.join(V5, "data")
    OUT4 = os.path.join(V5, "out")
# v5 extra SAM classes (wide frame): occluders in front of the facade, sky, rooftop items
for _k, _v in {"pole": dict(kind="occluder", depth=0, zh="電線桿"), "wire": dict(kind="occluder", depth=0, zh="電線"),
               "person": dict(kind="occluder", depth=0, zh="行人"), "street_sign": dict(kind="occluder", depth=0, zh="路標"),
               "sky": dict(kind="sky", depth=0, zh="天空"), "water_tank": dict(kind="solid", depth=+0.5, zh="水塔")}.items():
    ELEM.setdefault(_k, _v)
import sys as _s; _s.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import repo_config as cfg  # noqa: E402
SRC = cfg.PHOTOS
META = json.load(open(os.path.join(ROOT, "previews", "_meta.json"), encoding="utf-8"))

# milestone-1 set (doc v4 section 8): complete / mid+roof-add only / corner / storefront / truncated top
M1 = ["IMG_0688/B1", "IMG_0912/B2", "IMG_0815/B1", "IMG_0815/B1s", "IMG_0938/B1", "IMG_0944/B1"]
# v5 milestone (note v5 section 9): M1 + corner 0773 (both faces) + curved corner 0933 + 0938 B2 (user's example)
M5 = M1 + ["IMG_0773/B1", "IMG_0773/B2", "IMG_0933/B1", "IMG_0933/B2", "IMG_0938/B2"]
# corner-detection acceptance (note v5 section 6): 8 hand-marked corners (main faces) + 10 non-corner facades
CORNER_POS = ["IMG_0255/B1", "IMG_0761/B1", "IMG_0763/B1", "IMG_0773/B1", "IMG_0815/B1", "IMG_0942/B1",
              "IMG_1126 - 複製/B1", "IMG_1127 - 複製/B1"]
CORNER_NEG = ["IMG_0688/B1", "IMG_0912/B2", "IMG_0938/B1", "IMG_0938/B2", "IMG_0944/B1", "IMG_0938/B3",
              "IMG_0609/B1", "IMG_0859/B1", "IMG_0951/B1", "IMG_0816/B1"]

CAM_H = 1.5          # phone camera height above ground (m); street view ~2.5
FLOOR_PRIOR = 3.0    # only when nothing better is available
OPEN_SUPPORT = 0.15   # min mean opening-class vote inside an opening (grille-only evidence rejected)
SLAB_OFFSET_M = 0.23  # v2 cuts sit at window heads; labelled floor lines (slabs) are this much higher (TUNE median)

# ---- S / I / F / A layers (doc v4 section 4)
OPENING_CLS = {"window", "door", "storefront", "shutter", "arch", "slot"}       # holes in S, filled by I
S_RELIEF = {"ledge", "fin", "pilaster", "column", "balcony_wall", "planter", "canopy", "frame", "block"}
F_CLS = {"grille", "ac", "pipe", "sign", "letters", "awning", "railing", "shutter_box"}
SITE_CLS = {"fence", "gate", "pier_gate"}
OCCL = {"tree", "vehicle", "pole", "wire", "person", "street_sign"}
INFILL_OF = {"window": "I_window", "arch": "I_window_arch", "door": "I_door", "storefront": "I_storefront",
             "shutter": "I_shutter", "slot": "I_slot"}

# depth levels (doc table, metres relative to main wall, + = toward street)
D_LEVELS = [("D-1", -9.0, -0.06), ("D0", -0.06, 0.06), ("D+1", 0.06, 0.20), ("D+2", 0.20, 0.60), ("D+3", 0.60, 9.0)]


def d_level(v):
    for name, a, b in D_LEVELS:
        if a <= v < b:
            return name
    return "D0"


def bdir2(key):
    return os.path.join(OUT2, *key.split("/"))


def bdir4(key):
    d = os.path.join(OUT4, *key.split("/"))
    os.makedirs(d, exist_ok=True)
    return d


def read_gray(p):
    """cv2.imread fails on non-ASCII paths ('IMG_1126 - 複製'): PIL instead"""
    return np.asarray(Image.open(p).convert("L")) if os.path.exists(p) else None


def write_gray(p, a):
    Image.fromarray(np.asarray(a, np.uint8)).save(p)


def jload(p):
    return json.load(open(p, encoding="utf-8"))


def load_photo(photo, scale=0.25):
    m = META[photo]
    img = ImageOps.exif_transpose(Image.open(os.path.join(SRC, m["file"]))).convert("RGB")
    W, H = img.size
    img = img.resize((int(W * scale), int(H * scale)), Image.BILINEAR)
    return np.asarray(img), (W, H)


def horizon_rect_y(H, f, full_wh):
    """Camera horizon row in the rectified facade.
    rect = C.T.K.R.K^-1 (full px); its 3rd row is r3^T K^-1 with r3 the virtual (level) optical axis,
    so the virtual principal point K.r3 maps to the horizon row of the rectified view."""
    Wf, Hf = full_wh
    K = np.array([[f, 0, Wf / 2], [0, f, Hf / 2], [0, 0, 1.0]])
    r3 = K.T @ np.asarray(H)[2]
    r3 /= np.linalg.norm(r3)
    if r3[2] < 0:
        r3 = -r3
    p = np.asarray(H) @ (K @ r3)
    return float(p[1] / p[2]), r3


def to_full(Hinv, pts):
    p = np.c_[pts, np.ones(len(pts))] @ np.asarray(Hinv).T
    return p[:, :2] / p[:, 2:3]


def soft_iou(a, b):
    return float(np.minimum(a, b).sum() / max(1e-6, np.maximum(a, b).sum()))


def snap_values(vals, tol):
    """cluster 1-D coordinates (sorted single-link) -> mapping value -> cluster mean"""
    vs = sorted(set(round(float(v), 3) for v in vals))
    groups, cur = [], []
    for v in vs:
        if cur and v - cur[-1] > tol:
            groups.append(cur); cur = []
        cur.append(v)
    if cur:
        groups.append(cur)
    return {v: round(float(np.mean(g)), 3) for g in groups for v in g}, [round(float(np.mean(g)), 3) for g in groups]
