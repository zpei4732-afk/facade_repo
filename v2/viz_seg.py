"""Contact sheet of SAM3 class masks over the rectified facade (for checking)."""
import sys, os, json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

d = sys.argv[1]
thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.4
img = Image.open(os.path.join(d, "rect.jpg")).convert("RGB")
seg = np.load(os.path.join(d, "seg.npz"))
keys = [k for k in seg.files if not k.startswith("_")]
W, H = img.size
th = 520
tw = int(W * th / H)
font = ImageFont.truetype("arial.ttf", 16)
cols = 7
rows = (len(keys) + cols - 1) // cols
sheet = Image.new("RGB", (cols * (tw + 6), rows * (th + 24)), "white")
base = img.resize((tw, th))
for i, k in enumerate(keys):
    m = Image.fromarray(seg[k]).resize((tw, th))
    mm = (np.asarray(m) / 255.0) >= thr
    a = np.asarray(base).astype(np.float32) * 0.45
    a[mm] = a[mm] * 0.3 + np.array([255, 40, 40]) * 0.7 + 0
    a[mm] = np.asarray(base).astype(np.float32)[mm] * 0.5 + np.array([255, 30, 30]) * 0.5
    tile = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    x, y = (i % cols) * (tw + 6), (i // cols) * (th + 24)
    sheet.paste(tile, (x, y + 22))
    ImageDraw.Draw(sheet).text((x + 2, y + 2), f"{k} {mm.mean()*100:.1f}%", fill=(0, 0, 0), font=font)
out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(d, "seg_sheet.jpg")
sheet.save(out, quality=85)
print(out)
