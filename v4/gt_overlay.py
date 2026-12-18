"""GT vs predicted openings on the rect image: green = GT, cyan = matched prediction, red = unmatched prediction."""
import os, glob
import numpy as np, cv2
from PIL import Image, ImageDraw
from common4 import *
from gt_eval import predicted_openings, shape_iou

out = []
for f in sorted(glob.glob(os.path.join(HERE, "gt", "*.json"))):
    G = jload(f)
    if not G.get("openings"):
        continue
    k = G["key"]
    B = jload(os.path.join(OUT4, *k.split("/"), "building.json"))
    im = Image.open(os.path.join(bdir2(k), "rect.jpg")).convert("RGB")
    d = ImageDraw.Draw(im)
    gt = [{"box": (o["x"], o["y"], o["x"] + o["w"], o["y"] + o["h"]), "shape": o.get("shape") or "rect", "pts": o.get("pts")} for o in G["openings"]]
    for g in gt:
        d.rectangle(g["box"], outline=(0, 255, 0), width=8)
    for b in B["bands_px"]:
        d.line([0, b["y1"], im.width, b["y1"]], fill=(255, 255, 0), width=3)
        d.text((10, b["y0"] + 10), f'{b["role"]} {b["module"]}', fill=(255, 255, 0))
    for p in predicted_openings(B):
        ok = any(shape_iou(p, g) > 0.5 for g in gt)
        d.rectangle([int(v) for v in p["box"]], outline=(0, 220, 255) if ok else (255, 40, 40), width=4)
    im.thumbnail((420, 900)); out.append(im)
S = Image.new("RGB", (430 * len(out), 900), "white")
for i, t in enumerate(out):
    S.paste(t, (i * 430, 0))
p = os.path.join(HERE, "gt_openings_overlay.jpg"); S.save(p, quality=85); print(p)
