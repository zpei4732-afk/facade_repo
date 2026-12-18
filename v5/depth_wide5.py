"""
v5: Depth Pro on the original photo, tight crop around the wide canvas, warped into the wide frame (half res),
then scale/offset-matched to the v2 fused depth inside the old rect box (the v2 values are kept there).
Run with ComfyUI's python:  C:\\ComfyUI_windows_portable\\python_embeded\\python.exe depth_wide5.py [keys...]
Writes v5/data/<photo>/<id>/wide_depth.npz  (depth m float16 at canvas/2, f_full, focal_dp_crop, full_size)
"""
import os, sys, json, math, time
import numpy as np, torch, cv2
from PIL import Image, ImageOps
from transformers import DepthProImageProcessor, DepthProForDepthEstimation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
import sys as _s; _s.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import repo_config as cfg  # noqa: E402
SRC = cfg.PHOTOS
META = json.load(open(os.path.join(ROOT, "previews", "_meta.json"), encoding="utf-8"))
DATA5 = os.path.join(HERE, "data")
dev = "cuda"
proc = cfg.load_pretrained(DepthProImageProcessor, "apple/DepthPro-hf")
model = cfg.load_pretrained(DepthProForDepthEstimation, "apple/DepthPro-hf", torch_dtype=torch.float16).to(dev).eval()


def run_dp(crop, f_full):
    ch, cw = crop.shape[:2]
    inputs = proc(images=Image.fromarray(crop), return_tensors="pt").to(dev)
    inputs["pixel_values"] = inputs["pixel_values"].half()
    with torch.no_grad():
        out = model(**inputs)
    inv = out.predicted_depth[0].float()
    inv = torch.nn.functional.interpolate(inv[None, None], size=(ch, cw), mode="bilinear", align_corners=False)[0, 0]
    fov = float(out.field_of_view[0]) if out.field_of_view is not None else float("nan")
    f_dp = 0.5 * cw / math.tan(math.radians(fov) / 2) if np.isfinite(fov) else float("nan")
    return (f_full / (torch.clamp(inv, min=1e-4) * cw)).cpu().numpy(), f_dp


keys = sys.argv[1:] or [os.path.relpath(r, DATA5).replace(os.sep, "/") for r, _, fs in os.walk(DATA5) if "wide.json" in fs]
cache = {}
for k in keys:
    t = time.time()
    d = os.path.join(DATA5, *k.split("/"))
    WJ = json.load(open(os.path.join(d, "wide.json"), encoding="utf-8"))
    photo = k.split("/")[0]
    path = os.path.join(SRC, META[photo]["file"])
    if photo not in cache:
        cache = {photo: np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))}
    full = cache[photo]
    Hf, Wf = full.shape[:2]
    ex = Image.open(path).getexif().get_ifd(0x8769)
    f_full = (ex.get(0xA405) or 28) / 43.2666 * math.hypot(Wf, Hf)
    Hw = np.asarray(WJ["H_full_to_wide"]); Wc, Hc = WJ["size"]
    valid = np.asarray(Image.open(os.path.join(d, "wide_valid.png")).convert("L")) > 0
    ys, xs = np.where(valid[::8, ::8])
    pts = np.c_[xs * 8, ys * 8].astype(np.float64).reshape(-1, 1, 2)
    fp = cv2.perspectiveTransform(pts, np.linalg.inv(Hw)).reshape(-1, 2)
    x0, y0 = fp.min(0); x1, y1 = fp.max(0)
    x0, y0 = int(max(0, x0 - 20)), int(max(0, y0 - 20)); x1, y1 = int(min(Wf, x1 + 20)), int(min(Hf, y1 + 20))
    dc, f_dp = run_dp(full[y0:y1, x0:x1], f_full)
    Tt = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.0]])
    dw = cv2.warpPerspective(dc.astype(np.float32), np.diag([0.5, 0.5, 1.0]) @ Hw @ Tt, (Wc // 2, Hc // 2),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    dw[~cv2.resize(valid.astype(np.uint8), (Wc // 2, Hc // 2), interpolation=cv2.INTER_NEAREST).astype(bool)] = np.nan
    # match to the v2 fused depth inside the old rect box and keep v2 values there
    old = np.load(os.path.join(ROOT, "v2", "out", *k.split("/"), "depth_rect.npz"))["depth"].astype(np.float32)
    ex_s, ex_t = WJ["ext_s"] // 2, WJ["ext_t"] // 2
    h, w = old.shape
    hh, ww = min(h, dw.shape[0] - ex_t), min(w, dw.shape[1] - ex_s)
    sub = dw[ex_t:ex_t + hh, ex_s:ex_s + ww]
    o = old[:hh, :ww]
    ok = np.isfinite(sub) & np.isfinite(o) & (sub > 0.5) & (o > 0.5)
    # Depth Pro is metric up to scale: one robust ratio (a free linear fit blew up on 0688: a=1.69, b=+4.9 m)
    a = float(np.median(o[ok] / sub[ok])) if ok.sum() > 500 else 1.0
    new = dw * a                                  # one consistent pass: silhouette / corner cues use this
    # fused map: v2 values inside the old box; outside, the new pass plus the inside residual extrapolated
    # smoothly (~1.5 m) so there is no step at the old box edge
    inside = np.zeros(dw.shape, bool); inside[ex_t:ex_t + hh, ex_s:ex_s + ww] = np.isfinite(o)
    r = np.zeros(dw.shape, np.float32)
    r[ex_t:ex_t + hh, ex_s:ex_s + ww] = np.where(np.isfinite(o) & np.isfinite(sub), o - sub * a, 0)
    ppm_h = WJ["px_per_m"] / 2
    sig = max(4.0, 1.5 * ppm_h)
    num = cv2.GaussianBlur(np.where(inside, r, 0).astype(np.float32), (0, 0), sig)
    den = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), sig)
    r_ext = np.where(den > 1e-3, num / np.maximum(den, 1e-6), 0)
    fused = new + r_ext * np.clip(den * 2, 0, 1)
    fused[inside] = old[:hh, :ww][inside[ex_t:ex_t + hh, ex_s:ex_s + ww]]
    np.savez_compressed(os.path.join(d, "wide_depth.npz"), depth=fused.astype(np.float16), depth_new=new.astype(np.float16),
                        scale=0.5, f_full=f_full, crop=np.array([x0, y0, x1, y1]), focal_dp_crop=f_dp,
                        full_size=np.array([Wf, Hf]), match=np.array([a, 0.0]))
    coef = (a, 0.0)
    print(k, "crop", (x1 - x0, y1 - y0), "match a=%.3f b=%.2f" % tuple(coef), "%.1fs" % (time.time() - t), flush=True)
