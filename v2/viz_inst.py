"""Per-class instance contact sheet (score >= thr) for checking SAM3 output."""
import sys, os, json
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def decode(rle, w, h):
    f = np.zeros(w * h, bool)
    r = np.asarray(rle).reshape(-1, 2)
    for s, n in r:
        f[s:s + n] = True
    return f.reshape(h, w)


def main(d, thr=0.5, out=None):
    img = Image.open(os.path.join(d, "rect.jpg")).convert("RGB")
    J = json.load(open(os.path.join(d, "inst.json")))
    W, H = img.size
    classes = sorted(set(i["cls"] for i in J["instances"]))
    th = 560; tw = int(W * th / H); sc = th / H
    font = ImageFont.truetype("arial.ttf", 15)
    cols = 8
    rows = (len(classes) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (tw + 6), rows * (th + 22)), "white")
    base = np.asarray(img.resize((tw, th))).astype(np.float32)
    rng = np.random.default_rng(1)
    for ci, c in enumerate(classes):
        a = base * 0.45
        n = 0
        for ins in J["instances"]:
            if ins["cls"] != c or ins["score"] < thr:
                continue
            x, y, w, h = ins["box"]
            m = decode(ins["rle"], w, h)
            mm = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((max(1, int(w * sc)), max(1, int(h * sc))))) > 127
            col = rng.integers(80, 255, 3)
            X, Y = int(x * sc), int(y * sc)
            sub = a[Y:Y + mm.shape[0], X:X + mm.shape[1]]
            mm = mm[:sub.shape[0], :sub.shape[1]]
            sub[mm] = base[Y:Y + mm.shape[0], X:X + mm.shape[1]][mm] * 0.35 + col * 0.65
            n += 1
        tile = Image.fromarray(a.clip(0, 255).astype(np.uint8))
        X0, Y0 = (ci % cols) * (tw + 6), (ci // cols) * (th + 22)
        sheet.paste(tile, (X0, Y0 + 20))
        ImageDraw.Draw(sheet).text((X0 + 2, Y0 + 2), f"{c} n={n}", fill=(0, 0, 0), font=font)
    out = out or os.path.join(d, "inst_sheet.jpg")
    sheet.save(out, quality=85)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.5)
