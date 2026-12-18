"""
Depth Pro on the ORIGINAL (un-warped) photo, cropped to each building, with the known EXIF focal length,
then the depth map is warped with the SAME homography as the photo -> depth_rect aligned 1:1 with rect.jpg.

  python_embeded/python.exe depth_crop.py [photo ...]
Writes per building: depth_rect.npz (metres, float16, rect resolution / 2), depth_rect.jpg (turbo), depth_qa.jpg
"""
import os, sys, json, glob, math, time
import numpy as np, torch, cv2
from PIL import Image, ImageOps
from transformers import DepthProImageProcessor, DepthProForDepthEstimation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
import sys as _s; _s.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import repo_config as cfg  # noqa: E402
SRC = cfg.PHOTOS
META = json.load(open(os.path.join(ROOT, "previews", "_meta.json"), encoding="utf-8"))
only = sys.argv[1:]
dev = "cuda"
proc = cfg.load_pretrained(DepthProImageProcessor, "apple/DepthPro-hf")
model = cfg.load_pretrained(DepthProForDepthEstimation, "apple/DepthPro-hf", torch_dtype=torch.float16).to(dev).eval()
cache = {}


def run_dp(crop, f_full):
    """Depth Pro on an un-warped crop with the known focal (Apple: depth = 1 / (inv * W / f)). Returns metres."""
    ch, cw = crop.shape[:2]
    inputs = proc(images=Image.fromarray(crop), return_tensors="pt").to(dev)
    inputs["pixel_values"] = inputs["pixel_values"].half()
    with torch.no_grad():
        out = model(**inputs)
    inv = out.predicted_depth[0].float()
    inv = torch.nn.functional.interpolate(inv[None, None], size=(ch, cw), mode="bilinear", align_corners=False)[0, 0]
    fov = float(out.field_of_view[0]) if out.field_of_view is not None else float("nan")
    return (f_full / (torch.clamp(inv, min=1e-4) * cw)).cpu().numpy(), fov


def nan_blur(a, sig):
    v = np.isfinite(a)
    num = cv2.GaussianBlur(np.where(v, a, 0).astype(np.float32), (0, 0), sig)
    den = cv2.GaussianBlur(v.astype(np.float32), (0, 0), sig)
    return np.where(den > 1e-3, num / np.maximum(den, 1e-6), np.nan)


def turbo(d):
    v = d[np.isfinite(d)]
    lo, hi = np.percentile(v, 2), np.percentile(v, 98)
    n = np.clip((d - lo) / max(1e-6, hi - lo), 0, 1)
    n = np.nan_to_num(n, nan=0)
    return cv2.applyColorMap((255 - n * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]


photos = {}
for d in sorted(glob.glob(os.path.join(HERE, "out", "*", "*"))):
    if os.path.isdir(d) and os.path.exists(os.path.join(d, "rect.json")):
        photos.setdefault(os.path.basename(os.path.dirname(d)), []).append(d)

for photo, dirs in photos.items():
    if only and photo not in only:
        continue
    t = time.time()
    path = os.path.join(SRC, META[photo]["file"])
    full = np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
    Hf, Wf = full.shape[:2]
    ex = Image.open(path).getexif().get_ifd(0x8769)
    f_full = (ex.get(0xA405) or 28) / 43.2666 * math.hypot(Wf, Hf)
    # ONE crop per photo = union of all its buildings' footprints (+8 %): shared context -> consistent scale
    pts = []
    for d in dirs:
        rj = json.load(open(os.path.join(d, "rect.json"), encoding="utf-8"))
        Hm = np.array(rj["H_full_to_rect"]); Wr, Hr = rj["size"]
        pts.append(cv2.perspectiveTransform(np.float64([[[0, 0]], [[Wr, 0]], [[Wr, Hr]], [[0, Hr]]]), np.linalg.inv(Hm)).reshape(-1, 2))
    pts = np.concatenate(pts)
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    mx, my = 0.08 * (x1 - x0), 0.08 * (y1 - y0)
    x0, y0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
    x1, y1 = int(min(Wf, x1 + mx)), int(min(Hf, y1 + my))
    crop = full[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    inputs = proc(images=Image.fromarray(crop), return_tensors="pt").to(dev)
    inputs["pixel_values"] = inputs["pixel_values"].half()
    with torch.no_grad():
        out = model(**inputs)
    inv = out.predicted_depth[0].float()  # canonical inverse depth at model resolution
    inv = torch.nn.functional.interpolate(inv[None, None], size=(ch, cw), mode="bilinear", align_corners=False)[0, 0]
    depth = (f_full / (torch.clamp(inv, min=1e-4) * cw)).cpu().numpy()   # metric with the KNOWN focal (Apple: 1/(inv*W/f))
    fov_dp = float(out.field_of_view[0]) if out.field_of_view is not None else float("nan")
    f_dp = 0.5 * cw / math.tan(math.radians(fov_dp) / 2) if np.isfinite(fov_dp) else float("nan")
    T = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.0]])
    for d in dirs:
        rj = json.load(open(os.path.join(d, "rect.json"), encoding="utf-8"))
        Hm = np.array(rj["H_full_to_rect"]); Wr, Hr = rj["size"]
        # warp the depth with the photo's homography (crop -> full -> rect), half rect resolution
        Hd = np.diag([0.5, 0.5, 1.0]) @ Hm @ T
        du = cv2.warpPerspective(depth.astype(np.float32), Hd, (Wr // 2, Hr // 2), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        # detail pass: tight crop of THIS building (more Depth Pro pixels on the facade -> sharper structure)
        cs = cv2.perspectiveTransform(np.float64([[[0, 0]], [[Wr, 0]], [[Wr, Hr]], [[0, Hr]]]), np.linalg.inv(Hm)).reshape(-1, 2)
        a0, b0 = cs.min(0); a1, b1 = cs.max(0)
        ma, mb = 0.05 * (a1 - a0), 0.05 * (b1 - b0)
        a0, b0 = int(max(0, a0 - ma)), int(max(0, b0 - mb)); a1, b1 = int(min(Wf, a1 + ma)), int(min(Hf, b1 + mb))
        dt_c, _ = run_dp(full[b0:b1, a0:a1], f_full)
        Tt = np.array([[1, 0, a0], [0, 1, b0], [0, 0, 1.0]])
        dt = cv2.warpPerspective(dt_c.astype(np.float32), np.diag([0.5, 0.5, 1.0]) @ Hm @ Tt, (Wr // 2, Hr // 2),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
        # fuse: scale/offset of the tight pass matched to the shared photo pass, then
        # low frequencies (> ~1 m) from the photo pass + high frequencies from the tight pass
        ok = np.isfinite(du) & np.isfinite(dt)
        if ok.sum() > 500:
            A = np.c_[dt[ok], np.ones(ok.sum())]
            coef = np.linalg.lstsq(A, du[ok], rcond=None)[0]
            dts = dt * coef[0] + coef[1]
            ppm_half = json.load(open(os.path.join(d, "stack.json"), encoding="utf-8"))["px_per_m"] / 2 if os.path.exists(os.path.join(d, "stack.json")) else 80
            sig = max(4.0, 0.8 * ppm_half)
            dr = nan_blur(du, sig) + (dts - nan_blur(dts, sig))
            dr = np.where(np.isfinite(dr), dr, du).astype(np.float32)
        else:
            dr = du
        np.savez_compressed(os.path.join(d, "depth_rect.npz"), depth=dr.astype(np.float16), scale=0.5, f_full=f_full,
                            crop=np.array([x0, y0, x1, y1]), focal_dp_crop=f_dp, full_size=np.array([Wf, Hf]))
        vis = turbo(dr)
        Image.fromarray(vis).save(os.path.join(d, "depth_rect.jpg"), quality=88)
        rect = np.asarray(Image.open(os.path.join(d, "rect.jpg")).convert("RGB"))
        rs = cv2.resize(rect, (Wr // 2, Hr // 2), interpolation=cv2.INTER_AREA)
        blend = (rs.astype(np.float32) * 0.45 + vis.astype(np.float32) * 0.55).astype(np.uint8)
        Image.fromarray(np.concatenate([rs, vis, blend], axis=1)).save(os.path.join(d, "depth_qa.jpg"), quality=85)
        print(os.path.relpath(d, HERE), "crop", (cw, ch), "Z med %.1f m" % np.nanmedian(dr),
              "f EXIF %.0f / DP %.0f px(full)" % (f_full, f_dp), "%.1fs" % (time.time() - t), flush=True)

