"""Zoomed review of proposed cut moves: photo strip around each cut, old cut yellow, depth edge cyan."""
import os, json, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from common import *

F = json.load(open(os.path.join(HERE, "depth_check.json"), encoding="utf-8"))
font = ImageFont.truetype("arial.ttf", 14)
tiles = []
for key, f in F.items():
    for c in f["cuts"]:
        if not (c.get("depth_edge") is not None and c["delta_px"] and (c.get("snapped") or abs(c["delta_px"]) > 10)):
            continue
        photo, bid = key.split("/")
        d = os.path.join(OUT, photo, bid)
        img = Image.open(os.path.join(d, "rect.jpg")).convert("RGB")
        rel = Image.open(os.path.join(d, "relief.jpg")).convert("RGB").resize(img.size)
        y = c["cut"]
        y0, y1 = max(0, y - 260), min(img.height, y + 260)
        a = img.crop((0, y0, img.width, y1)); b = rel.crop((0, y0, img.width, y1))
        s = 300 / a.height
        a = a.resize((int(a.width * s), 300)); b = b.resize(a.size)
        t = Image.new("RGB", (a.width * 2 + 4, 320), "white")
        t.paste(a, (0, 20)); t.paste(b, (a.width + 4, 20))
        dr = ImageDraw.Draw(t)
        for xo in (0, a.width + 4):
            yy = 20 + (y - y0) * s; dr.line([(xo, yy), (xo + a.width, yy)], fill=(255, 220, 0), width=2)
            yy = 20 + (c["depth_edge"] - y0) * s; dr.line([(xo, yy), (xo + a.width, yy)], fill=(0, 230, 255), width=2)
        dr.text((2, 2), f"{photo.replace('IMG_', '')[:8]}/{bid} {c['cut']}->{c['depth_edge']} r{c['edge_ratio']} {f['method'][:8]}", fill=(0, 0, 0), font=font)
        tiles.append(t)
per = 3
for k in range(0, len(tiles), per * 2):
    grp = tiles[k:k + per * 2]
    rows = [grp[i:i + per] for i in range(0, len(grp), per)]
    W = max(sum(t.width + 6 for t in r) for r in rows)
    sh = Image.new("RGB", (W, 326 * len(rows)), "white")
    for ri, r in enumerate(rows):
        x = 0
        for t in r:
            sh.paste(t, (x, ri * 326)); x += t.width + 6
    sh.save(os.path.join(sys.argv[1] + f"_{k // (per * 2)}.jpg"), quality=85)
print(len(tiles), "tiles")

