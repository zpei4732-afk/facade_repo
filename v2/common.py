"""Shared helpers for v2 (system python)."""
import os, json, glob, math
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")

# element classes: drawing / depth / colour-statistics metadata
#   kind: opening (filled grey in elevation), solid (outline), sign (outline + rails), occluder (ignored)
#   depth_m: + protrudes toward street, - recessed (guess used for side profile + GN extrusion)
ELEM = {
    "storefront": dict(kind="opening", depth=-0.25, zh="店面玻璃/門"),
    "door":       dict(kind="opening", depth=-0.20, zh="門"),
    "shutter":    dict(kind="opening", depth=-0.15, zh="鐵捲門"),
    "window":     dict(kind="opening", depth=-0.12, zh="窗/玻璃"),
    "grille":     dict(kind="solid",   depth=+0.35, zh="鐵窗"),
    "slot":       dict(kind="opening", depth=-0.15, zh="通風長孔"),
    "frame":      dict(kind="solid",   depth=+0.08, zh="窗框飾"),
    "block":      dict(kind="solid",   depth=+0.05, zh="裝飾塊"),
    "column":     dict(kind="solid",   depth=+0.05, zh="壁柱"),
    "railing":    dict(kind="solid",   depth=+0.90, zh="陽台欄杆"),
    "awning":     dict(kind="solid",   depth=+0.90, zh="雨遮"),
    "ac":         dict(kind="solid",   depth=+0.45, zh="冷氣"),
    "pipe":       dict(kind="solid",   depth=+0.10, zh="管線"),
    "sign":       dict(kind="sign",    depth=+0.15, zh="招牌"),
    "letters":    dict(kind="sign",    depth=+0.05, zh="立體字"),
    "roof_add":   dict(kind="solid",   depth=-0.30, zh="頂加"),
    "tree":       dict(kind="occluder", depth=0, zh="樹"),
    "vehicle":    dict(kind="occluder", depth=0, zh="車"),
    # second SAM pass: wall relief / fence
    "balcony_wall": dict(kind="relief", depth=+0.90, zh="陽台欄板"),
    "ledge":      dict(kind="relief",  depth=+0.15, zh="水平飾帶/簷"),
    "fin":        dict(kind="relief",  depth=+0.30, zh="直向鰭板"),
    "pilaster":   dict(kind="relief",  depth=+0.08, zh="壁柱"),
    "planter":    dict(kind="relief",  depth=+0.40, zh="花台"),
    "canopy":     dict(kind="relief",  depth=+0.60, zh="窗簷/雨庇"),
    "band":       dict(kind="relief",  depth=+0.10, zh="水平帶(材質)"),
    "pier":       dict(kind="relief",  depth=+0.10, zh="直向柱帶(材質)"),
    "panel":      dict(kind="relief",  depth=0.00, zh="面材分區"),
    "recess":     dict(kind="relief",  depth=-0.10, zh="凹入(深度偵測)"),
    "arch":       dict(kind="opening", depth=-0.12, zh="拱窗"),
    "fence":      dict(kind="fence",   depth=0.00, zh="圍牆"),
    "gate":       dict(kind="fence",   depth=0.00, zh="大門"),
    "pier_gate":  dict(kind="fence",   depth=0.00, zh="門柱"),
    "shutter_box": dict(kind="shutter_part", depth=+0.10, zh="鐵捲門捲箱"),
    "shutter_rail": dict(kind="shutter_part", depth=+0.05, zh="鐵捲門側柱/導軌"),
}
ALIAS = {"pier": "pier_gate"}  # SAM 'brick gate pillar' class key in inst_extra.json
# when two instances overlap, the earlier class in this list wins the pixels
PRIORITY = ["tree", "vehicle", "sign", "letters", "ac", "pipe", "awning", "railing", "grille", "shutter",
            "storefront", "door", "window", "slot", "block", "frame", "column", "roof_add"]
OPENING_BAND = {"window", "grille", "storefront", "door", "shutter"}
SCORE_MIN = 0.5


def decode(rle, w, h):
    f = np.zeros(w * h, bool)
    r = np.asarray(rle, dtype=np.int64).reshape(-1, 2)
    for s, n in r:
        f[s:s + n] = True
    return f.reshape(h, w)


def load_instances(d, score_min=SCORE_MIN):
    p = os.path.join(d, "inst.json")
    if not os.path.exists(p):
        return None, []
    J = json.load(open(p))
    W, H = J["size"]
    insts = list(J["instances"])
    pe = os.path.join(d, "inst_extra.json")
    if os.path.exists(pe):
        insts += [{**i, "cls": ALIAS.get(i["cls"], i["cls"])} for i in json.load(open(pe))["instances"]]
    out = []
    for i in insts:
        if i["score"] < score_min or i["cls"] not in ELEM:
            continue
        x, y, w, h = i["box"]
        m = decode(i["rle"], w, h)
        out.append({**i, "m": m})
    return (W, H), out


def paste(ins, W, H):
    full = np.zeros((H, W), bool)
    x, y, w, h = ins["box"]
    full[y:y + h, x:x + w] = ins["m"][:max(0, H - y), :max(0, W - x)]
    return full


def rgb_to_lab(rgb_u8):
    a = np.asarray(rgb_u8, np.float32).reshape(-1, 1, 3) / 255.0
    return cv2.cvtColor(a, cv2.COLOR_RGB2LAB).reshape(-1, 3)


def lab_to_rgb(lab):
    a = np.asarray(lab, np.float32).reshape(-1, 1, 3)
    return np.clip(cv2.cvtColor(a, cv2.COLOR_LAB2RGB).reshape(-1, 3) * 255, 0, 255).round().astype(int)


def hexc(rgb):
    return "#%02x%02x%02x" % tuple(int(c) for c in rgb)


def jdump(obj, path):
    json.dump(obj, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o)))


def building_dirs(only=None):
    for d in sorted(glob.glob(os.path.join(OUT, "*", "*"))):
        if not os.path.isdir(d):
            continue
        photo = os.path.basename(os.path.dirname(d))
        if only and photo not in only:
            continue
        yield photo, os.path.basename(d), d
