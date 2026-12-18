"""Contact sheet of stack overlays: python sheet.py <out.jpg> [photo ...]"""
import sys, os
from PIL import Image, ImageDraw, ImageFont
from common import building_dirs

out = sys.argv[1]
only = sys.argv[2:] or None
H = int(os.environ.get("SHEET_H", 460))
font = ImageFont.truetype("arial.ttf", 15)
ims = []
for photo, bid, d in building_dirs(only):
    p = os.path.join(d, "stack_overlay.jpg")
    if os.path.exists(p):
        im = Image.open(p)
        ims.append((f"{photo.replace('IMG_', '')[:8]} {bid}", im.resize((min(int(H * 0.95), int(im.width * H / im.height)), H))))
per_row = int(os.environ.get("SHEET_N", 9))
rows = [ims[i:i + per_row] for i in range(0, len(ims), per_row)]
Wt = max(sum(i.width + 6 for _, i in r) for r in rows)
sh = Image.new("RGB", (Wt, len(rows) * (H + 22)), "white")
for ri, r in enumerate(rows):
    x = 0
    for t, i in r:
        sh.paste(i, (x, ri * (H + 22) + 20))
        ImageDraw.Draw(sh).text((x + 2, ri * (H + 22) + 2), t, fill=(0, 0, 0), font=font)
        x += i.width + 6
sh.save(out, quality=82)
print(out, len(ims))
