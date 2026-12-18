"""Rectified facades with a fine y-ruler (thin line every 50 px, label every 100) for manual cut annotation.
python ruler_sheet.py <out_prefix> [per_sheet] [height]"""
import sys, os, glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import building_dirs

prefix = sys.argv[1]
per = int(sys.argv[2]) if len(sys.argv) > 2 else 5
Hd = int(sys.argv[3]) if len(sys.argv) > 3 else 950
font = ImageFont.truetype("arial.ttf", 15)
items = []
for photo, bid, d in building_dirs():
    p = os.path.join(d, "rect.jpg")
    if not os.path.exists(p):
        continue
    im = Image.open(p).convert("RGB")
    H = im.height
    s = Hd / H
    w = min(int(im.width * s), 900)
    im = im.resize((w, Hd))
    dr = ImageDraw.Draw(im, "RGBA")
    for y in range(0, H, 50):
        yy = int(y * s)
        major = y % 100 == 0
        dr.line([(0, yy), (w, yy)], fill=(255, 255, 0, 150 if major else 60), width=1)
        if major:
            dr.text((w - 44, yy - 8), str(y), fill=(255, 255, 0, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    items.append((f"{photo.replace('IMG_', '')} {bid}", im))
k = 0
for i in range(0, len(items), per):
    grp = items[i:i + per]
    W = sum(im.width + 8 for _, im in grp)
    sh = Image.new("RGB", (W, Hd + 22), "white")
    x = 0
    for t, im in grp:
        sh.paste(im, (x, 22))
        ImageDraw.Draw(sh).text((x + 2, 2), t, fill=(0, 0, 0), font=font)
        x += im.width + 8
    sh.save(f"{prefix}_{k:02d}.jpg", quality=82)
    k += 1
print(k, "sheets", len(items), "faces")
