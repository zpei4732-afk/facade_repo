"""
Apple Depth Pro (metric monocular depth) on every original photo, GPU, via transformers (ComfyUI python).
  python_embeded/python.exe depth_pro_run.py [photo ...]
Writes v2/depth/<photo>.npz : depth (float16, metres, long side 1536), focal_px (at that res), exif focal (same res)
"""
import os, sys, json, glob, math, time
import numpy as np, torch
from PIL import Image, ImageOps
from transformers import DepthProImageProcessorFast, DepthProForDepthEstimation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
import sys as _s; _s.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import repo_config as cfg  # noqa: E402
SRC = cfg.PHOTOS
OUT = os.path.join(HERE, "depth")
os.makedirs(OUT, exist_ok=True)
META = json.load(open(os.path.join(ROOT, "previews", "_meta.json"), encoding="utf-8"))
only = sys.argv[1:]

dev = "cuda"
proc = cfg.load_pretrained(DepthProImageProcessorFast, "apple/DepthPro-hf")
model = cfg.load_pretrained(DepthProForDepthEstimation, "apple/DepthPro-hf", torch_dtype=torch.float16).to(dev).eval()
for key, m in META.items():
    if only and key not in only:
        continue
    outp = os.path.join(OUT, key + ".npz")
    if os.path.exists(outp) and not only:
        continue
    t = time.time()
    path = os.path.join(SRC, m["file"])
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    W0, H0 = img.size
    s = 1536 / max(W0, H0)
    small = img.resize((round(W0 * s), round(H0 * s)), Image.LANCZOS)
    inputs = proc(images=small, return_tensors="pt").to(dev)
    inputs["pixel_values"] = inputs["pixel_values"].half()
    with torch.no_grad():
        out = model(**inputs)
    post = proc.post_process_depth_estimation(out, target_sizes=[(small.height, small.width)])[0]
    depth = post["predicted_depth"].float().cpu().numpy()
    fpx = float(post["focal_length"]) if post.get("focal_length") is not None else float("nan")
    ex = Image.open(path).getexif().get_ifd(0x8769)
    f35 = ex.get(0xA405) or 28
    f_exif = f35 / 43.2666 * math.hypot(small.width, small.height)
    np.savez_compressed(outp, depth=depth.astype(np.float16), focal_px=fpx, focal_exif=f_exif, scale=s)
    print(key, small.size, "depth med %.1f m" % np.median(depth), "focal DP %.0f / EXIF %.0f px" % (fpx, f_exif),
          "%.1fs" % (time.time() - t), flush=True)
