"""Make EXIF-corrected, grid-labelled previews for annotation (preview coords = original * scale)."""
import os, sys, json
from PIL import Image, ImageOps, ImageDraw, ImageFont

import sys as _s; _s.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import repo_config as cfg  # noqa: E402
SRC = cfg.PHOTOS
OUT = os.path.join(cfg.REPO, "previews")
LONG = 1000
os.makedirs(OUT, exist_ok=True)
font = ImageFont.truetype("arial.ttf", 13)
meta = {}
for fn in sorted(os.listdir(SRC)):
    if not fn.lower().endswith((".jpg", ".jpeg", ".png")):
        continue
    im = ImageOps.exif_transpose(Image.open(os.path.join(SRC, fn))).convert("RGB")
    W, H = im.size
    s = LONG / max(W, H)
    pv = im.resize((round(W * s), round(H * s)), Image.LANCZOS)
    d = ImageDraw.Draw(pv, "RGBA")
    for x in range(0, pv.width, 50):
        d.line([(x, 0), (x, pv.height)], fill=(255, 0, 255, 150 if x % 100 == 0 else 60), width=1)
        if x % 100 == 0:
            d.text((x + 2, 2), str(x), fill=(255, 255, 0, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    for y in range(0, pv.height, 50):
        d.line([(0, y), (pv.width, y)], fill=(0, 255, 255, 150 if y % 100 == 0 else 60), width=1)
        if y % 100 == 0:
            d.text((2, y + 2), str(y), fill=(255, 255, 0, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    key = os.path.splitext(fn)[0]
    pv.save(os.path.join(OUT, key + ".jpg"), quality=85)
    meta[key] = {"file": fn, "W": W, "H": H, "scale": s}
json.dump(meta, open(os.path.join(OUT, "_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(meta), "previews")
