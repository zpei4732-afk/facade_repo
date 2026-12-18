"""
v5: SAM 3.1 on the wide (un-cropped) facade, all v2 classes + sky / poles / wires / people / signs / water tanks.
Run with ComfyUI's python:  C:\\ComfyUI_windows_portable\\python_embeded\\python.exe sam_wide5.py [keys...]
Writes v5/data/<photo>/<id>/wide_inst.json  (same format as v2 inst.json, canvas coordinates)
"""
import sys, os, json, time
ARGS = sys.argv[1:]
sys.argv = [sys.argv[0]]
HERE = os.path.dirname(os.path.abspath(__file__))
import sys as _s; _s.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import repo_config as cfg  # noqa: E402
COMFY = cfg.require("COMFY_ROOT")
sys.path.insert(0, COMFY)
os.chdir(COMFY)
import numpy as np, torch
from PIL import Image
import nodes
from comfy_extras.nodes_sam3 import SAM3_Detect

CLASSES = {
    "window": [("window", 0.45)], "storefront": [("glass door", 0.45)], "shutter": [("rolling shutter door", 0.45)],
    "grille": [("metal window grille", 0.45)], "railing": [("balcony railing", 0.45)], "ac": [("air conditioner unit", 0.45)],
    "sign": [("shop signboard", 0.45), ("billboard", 0.45)], "letters": [("raised metal letters", 0.45)], "awning": [("awning", 0.45)],
    "slot": [("horizontal ventilation slot", 0.40)], "block": [("small square decorative tile block", 0.40)],
    "frame": [("window frame surround", 0.45)], "column": [("pillar", 0.45)], "pipe": [("drain pipe", 0.45)],
    "roof_add": [("corrugated metal roof", 0.40), ("rooftop metal shed", 0.40)],
    "tree": [("tree", 0.45)], "vehicle": [("scooter", 0.45), ("car", 0.45)],
    "balcony_wall": [("balcony parapet wall", 0.45)], "ledge": [("horizontal concrete ledge", 0.40)],
    "fin": [("vertical concrete fin", 0.40)], "pilaster": [("pilaster", 0.40)], "planter": [("planter box", 0.45)],
    "arch": [("arched window", 0.45)], "shutter_box": [("rolling shutter housing box", 0.40)],
    "canopy": [("concrete canopy over window", 0.40)],
    # v5 additions
    "sky": [("sky", 0.40)], "pole": [("utility pole", 0.45), ("street lamp", 0.45)], "wire": [("overhead power lines", 0.35)],
    "person": [("person", 0.45)], "street_sign": [("traffic sign", 0.45), ("traffic light", 0.45)],
    "water_tank": [("rooftop water tank", 0.45)],
}
EXTRA_SET = {"balcony_wall", "ledge", "fin", "pilaster", "planter", "arch", "shutter_box", "canopy"}

t0 = time.time()
model, clip = nodes.CheckpointLoaderSimple().load_checkpoint("sam3.1_multiplex_fp16.safetensors")[:2]
enc = nodes.CLIPTextEncode()


def multi_cond(text, max_det=60):
    c = enc.encode(clip, text)[0]
    emb, meta = c[0][0], dict(c[0][1])
    meta["sam3_multi_cond"] = [{"cond": emb, "attention_mask": meta.get("attention_mask"), "max_detections": max_det}]
    return [[emb, meta]]


COND = {(k, p): multi_cond(p) for k, lst in CLASSES.items() for p, _ in lst}
print("model+text ready", round(time.time() - t0, 1), "s", flush=True)


def tiles(W, H):
    s = min(W, H, 1600)
    step = int(s * 0.65)
    ys = list(range(0, max(1, H - s) + 1, step)); xs = list(range(0, max(1, W - s) + 1, step))
    if ys[-1] != H - s: ys.append(H - s)
    if xs[-1] != W - s: xs.append(W - s)
    return [(x, y, s) for y in ys for x in xs]


def rle(m):
    f = m.flatten().astype(np.int8)
    d = np.diff(np.r_[0, f, 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return np.c_[starts, ends - starts].flatten().tolist()


def iou_box(a, b):
    ax0, ay0, aw, ah = a; bx0, by0, bw, bh = b
    ix = max(0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0)); iy = max(0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter + 1e-6)


def segment(img):
    H, W = img.shape[:2]
    raw = []
    for (x0, y0, s) in tiles(W, H):
        t = img[y0:y0 + s, x0:x0 + s]
        if t.max() < 8:
            continue
        tile = torch.from_numpy(t.astype(np.float32) / 255.0)[None]
        for k, lst in CLASSES.items():
            for p, thr in lst:
                res = SAM3_Detect.execute(model=model, image=tile, conditioning=COND[(k, p)], threshold=thr,
                                          refine_iterations=1, individual_masks=True)
                masks, boxes = res.result[0], res.result[1][0]
                if masks is None or masks.shape[0] == 0:
                    continue
                m = (masks.float().cpu().numpy() > 0.5)
                for i, bd in enumerate(boxes[:len(m)]):
                    mi = m[i]
                    area = mi.mean()
                    if area < 2e-5 or (area > 0.6 and k != "sky"):
                        continue
                    ys, xs = np.where(mi)
                    bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                    touches = (by0 <= 1 and y0 > 0) or (by1 >= s - 1 and y0 + s < H) or (bx0 <= 1 and x0 > 0) or (bx1 >= s - 1 and x0 + s < W)
                    raw.append({"cls": k, "prompt": p, "score": float(bd["score"]), "cut": bool(touches),
                                "box": [int(x0 + bx0), int(y0 + by0), int(bx1 - bx0), int(by1 - by0)],
                                "mask": mi[by0:by1, bx0:bx1]})
    raw.sort(key=lambda d: (d["cut"], -d["score"]))
    keep = []
    for d in raw:
        if d["cls"] != "sky" and any(k["cls"] == d["cls"] and iou_box(k["box"], d["box"]) > 0.55 for k in keep):
            continue
        keep.append(d)
    return [{"cls": d["cls"], "prompt": d["prompt"], "score": round(d["score"], 3), "cut": d["cut"], "box": d["box"],
             "extra": d["cls"] in EXTRA_SET, "rle": rle(d["mask"])} for d in keep], (W, H)


DATA5 = os.path.join(HERE, "data")
keys = ARGS or [os.path.relpath(r, DATA5).replace(os.sep, "/") for r, _, fs in os.walk(DATA5) if "rect_wide.jpg" in fs]
for k in keys:
    d = os.path.join(DATA5, *k.split("/"))
    outp = os.path.join(d, "wide_inst.json")
    if os.environ.get("SKIP_DONE") == "1" and os.path.exists(outp):
        continue
    t = time.time()
    img = np.asarray(Image.open(os.path.join(d, "rect_wide.jpg")).convert("RGB"))
    out, (W, H) = segment(img)
    json.dump({"size": [W, H], "instances": out}, open(outp, "w"))
    print(k, len(out), "instances", round(time.time() - t, 1), "s", flush=True)
