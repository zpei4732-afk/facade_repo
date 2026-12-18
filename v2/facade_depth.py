"""
Facade relief from Apple Depth Pro (system python).

For every rectified facade:
  rect pixel -> original pixel (inverse homography) -> metric depth -> 3D point (EXIF intrinsics, same K as rectify)
  RANSAC plane on wall pixels (no SAM elements / occluders) -> facade plane
  relief(x,y) = signed distance to the plane in metres (+ toward street)
  metric scale: rect px per metre measured along the facade's x and y in 3D
  section profile: per row, 90th / 10th percentile relief (outer envelope / deepest recess)
Writes <building>/depth.npz (relief grid), depth.json (plane fit, noise, metric scale, profile), relief.jpg (QA)
"""
import os, sys, json, math
import numpy as np, cv2
from PIL import Image
from common import *

DEPTH_DIR = os.path.join(HERE, "depth")
STEP = 4  # rect px per relief sample


def relief_for(photo, bid, d):
    """Uses depth_rect.npz: Depth Pro run on the ORIGINAL photo (crop, known focal) and warped with the photo's homography."""
    dp = os.path.join(d, "depth_rect.npz")
    if not os.path.exists(dp) or not os.path.exists(os.path.join(d, "rect.json")):
        return None
    D = np.load(dp)
    Zr = D["depth"].astype(np.float32)          # aligned with rect.jpg at half resolution
    f = float(D["f_full"]); f_dp = float(D["focal_dp_crop"]); Wf, Hf = [int(v) for v in D["full_size"]]
    rj = json.load(open(os.path.join(d, "rect.json"), encoding="utf-8"))
    Hm = np.array(rj["H_full_to_rect"]); Wr, Hr = rj["size"]
    Hinv = np.linalg.inv(Hm)
    s2 = 2  # rect px per depth cell
    gh, gw = Zr.shape
    us, vs = np.meshgrid(np.arange(gw) * s2 + s2 / 2, np.arange(gh) * s2 + s2 / 2)
    q = Hinv @ np.stack([us.ravel(), vs.ravel(), np.ones(us.size)])
    q = q[:2] / q[2]
    xf, yf = q[0].reshape(us.shape), q[1].reshape(us.shape)   # original-photo pixel of every depth cell
    Z = Zr
    inside = np.isfinite(Z) & (Z > 0.5) & (Z < 300)
    X = (xf - Wf / 2) / f * Z
    Y = (yf - Hf / 2) / f * Z
    P = np.stack([X, Y, Z], -1)
    global STEP
    STEP = s2
    # wall mask on the relief grid
    img = np.asarray(Image.open(os.path.join(d, "rect.jpg")).convert("RGB"))
    _, insts = load_instances(d)
    em = np.zeros((Hr, Wr), bool)
    for ins in insts:
        em |= paste(ins, Wr, Hr)
    em = cv2.dilate(em.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    valid_px = img.max(2) > 6
    gy_i = np.clip(vs.astype(int), 0, Hr - 1)
    gx_i = np.clip(us.astype(int), 0, Wr - 1)
    wall = (~em & valid_px)[gy_i, gx_i] & inside
    # the roof addition is a separate, set-back volume: keep it out of the facade-plane fit
    st_p0 = os.path.join(d, "stack.json")
    if os.path.exists(st_p0):
        ry = json.load(open(st_p0, encoding="utf-8")).get("roof_y")
        if ry:
            wall &= vs > ry
    W3 = P[wall]
    if len(W3) < 200:
        return None
    medZ = float(np.median(W3[:, 2]))
    thr = max(0.05, 0.01 * medZ)
    rng = np.random.default_rng(0)
    Ws = W3[rng.choice(len(W3), min(len(W3), 30000), replace=False)]
    best_n, best_a, best_nv = -1, None, None
    for _ in range(400):
        a, b, c = Ws[rng.choice(len(Ws), 3, replace=False)]
        nv = np.cross(b - a, c - a)
        if np.linalg.norm(nv) < 1e-9:
            continue
        nv /= np.linalg.norm(nv)
        k = int((np.abs((Ws - a) @ nv) < thr).sum())
        if k > best_n:
            best_n, best_a, best_nv = k, a, nv
    best = np.abs((W3 - best_a) @ best_nv) < thr
    best_n = int(best.sum())
    C = W3[best].mean(0)
    cov = np.cov((W3[best] - C).T)
    n = np.linalg.eigh(cov)[1][:, 0]
    if n @ (-C) < 0:
        n = -n
    # corner test: separate planes on the left / right 40 % of wall points -> angle between normals
    def plane_n(pts):
        if len(pts) < 200:
            return None
        c0 = np.median(pts, 0)
        nn = np.linalg.eigh(np.cov((pts - c0).T))[1][:, 0]
        return nn if nn @ (-c0) > 0 else -nn
    ux = us[wall]
    nl = plane_n(W3[ux < 0.4 * Wr]); nr = plane_n(W3[ux > 0.6 * Wr])
    lr_angle = float(np.degrees(np.arccos(np.clip(abs(nl @ nr), -1, 1)))) if nl is not None and nr is not None else None
    # monocular depth has a smooth low-frequency bias (e.g. far upper floors too close) -> measure relief against the
    # LOCAL wall surface: wall-only depth, smoothly filled at ~1 m scale, minus the pixel depth, along the facade normal
    st_p = os.path.join(d, "stack.json")
    ppm_guess = json.load(open(st_p, encoding="utf-8"))["px_per_m"] if os.path.exists(st_p) else 150.0
    sig = max(3.0, 1.0 * ppm_guess / STEP)
    Zw = np.where(wall, Z, 0).astype(np.float32)
    Wt = wall.astype(np.float32)
    num = cv2.GaussianBlur(Zw, (0, 0), sig)
    den = cv2.GaussianBlur(Wt, (0, 0), sig)
    Zsurf = np.where(den > 0.02, num / np.maximum(den, 1e-6), np.nan)
    cos_t = abs(float(n[2]))
    mad = lambda v: float(1.4826 * np.median(np.abs(v - np.median(v)))) if len(v) else 9.0
    # (a) global plane relief: exact when the depth map is geometrically consistent
    rel_g = np.full(us.shape, np.nan, np.float32)
    rel_g[inside] = (P[inside] - C) @ n
    sig_g = mad(rel_g[wall & inside])
    # (b) local-surface relief: robust to smooth monocular bias
    rel_l = np.full(us.shape, np.nan, np.float32)
    ok_px = inside & np.isfinite(Zsurf)
    rel_l[ok_px] = (Zsurf[ok_px] - Z[ok_px]) * cos_t   # + = closer to the camera = toward the street
    sig_l = mad(rel_l[wall & ok_px])
    # (c) smooth cubic wall surface Z(u,v), robust (IRLS / Huber) on wall cells: absorbs monocular bending
    un, vn = us / Wr - 0.5, vs / Hr - 0.5
    feats = lambda a, b: np.stack([np.ones_like(a), a, b, a * a, a * b, b * b, a ** 3, a * a * b, a * b * b, b ** 3], -1)
    A = feats(un[wall], vn[wall]); zt = Z[wall]
    wgt = np.ones(len(zt))
    for _ in range(6):
        coef = np.linalg.lstsq(A * wgt[:, None], zt * wgt, rcond=None)[0]
        r = zt - A @ coef
        s_ = 1.4826 * np.median(np.abs(r)) + 1e-6
        wgt = np.where(np.abs(r) < 1.5 * s_, 1.0, 1.5 * s_ / np.abs(r))
    Zc = (feats(un, vn) @ coef).astype(np.float32)
    rel_c = np.full(us.shape, np.nan, np.float32)
    rel_c[inside] = (Zc[inside] - Z[inside]) * cos_t
    sig_c = mad(rel_c[wall & inside])
    # only reference surfaces defined over the WHOLE facade and too smooth to swallow structure
    # (the 1 m local surface erased set-backs / deep balconies -> dropped)
    cands = [(sig_g, rel_g, "global plane"), (sig_c, rel_c, "cubic wall surface")]
    sigma, rel, method = min(cands, key=lambda t: t[0])
    # metric scale along the facade axes (wall samples, neighbouring grid cells)
    dx = np.linalg.norm(P[:, 1:] - P[:, :-1], axis=-1)[wall[:, 1:] & wall[:, :-1]]
    dy = np.linalg.norm(P[1:] - P[:-1], axis=-1)[wall[1:] & wall[:-1]]
    ppm_x = STEP / float(np.median(dx)) if len(dx) > 50 else None
    ppm_y = STEP / float(np.median(dy)) if len(dy) > 50 else None
    # section profile (rows): outer envelope and deepest recess
    prof_out = np.nanpercentile(np.where(inside, rel, np.nan), 90, axis=1)
    prof_in = np.nanpercentile(np.where(inside, rel, np.nan), 10, axis=1)
    np.savez_compressed(os.path.join(d, "depth.npz"), relief=rel.astype(np.float16), step=STEP)
    # visual: hill-shaded relief (structure edges) x adaptive diverging colour (red = toward street, blue = recessed)
    # faithful visual: the fused Depth Pro depth itself (turbo, stretched to this facade's range) x gentle Lambert
    # shading computed from the same depth -> no plane subtraction / filtering that could hide structure
    cpm = max(1e-6, (ppm_x or 150) / STEP)                    # depth cells per metre
    vv = np.isfinite(Z) & inside
    zw = Z[wall & vv]
    lo, hi = (np.percentile(zw, 1), np.percentile(zw, 99)) if len(zw) > 50 else (np.percentile(Z[vv], 2), np.percentile(Z[vv], 98))
    pad = 0.35 * (hi - lo)
    lo, hi = lo - pad, hi + pad          # wall range + room for recesses / protrusions; background saturates
    nZ = np.clip((np.nan_to_num(Z, nan=hi) - lo) / max(1e-6, hi - lo), 0, 1)
    col = cv2.applyColorMap((255 - nZ * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1].astype(np.float32) / 255
    gyy, gxx = np.gradient(cv2.GaussianBlur(np.nan_to_num(Z, nan=float(hi)).astype(np.float32), (0, 0), 0.7) * cpm)
    gxx -= np.median(gxx[vv]); gyy -= np.median(gyy[vv])      # remove the facade's overall tilt to the camera
    L = np.array([-0.5, -0.6, 1.0]); L /= np.linalg.norm(L)
    lam = (gxx * L[0] + gyy * L[1] + L[2]) / np.sqrt(1 + gxx ** 2 + gyy ** 2) / L[2]
    shade = np.clip(0.8 + 0.6 * (lam - 1), 0.35, 1.2)
    rgb = (np.clip(col * shade[..., None], 0, 1) * 255).astype(np.uint8)
    rgb[~vv] = 0
    Image.fromarray(rgb).save(os.path.join(d, "relief.jpg"), quality=88)
    ok = sigma < max(0.08, 0.008 * medZ) and ppm_x and ppm_y and abs(ppm_x / ppm_y - 1) < 0.10
    res = {"photo": photo, "id": bid, "relief_method": method, "sigma_global_m": round(sig_g, 3), "sigma_local_m": round(sig_l, 3),
           "sigma_cubic_m": round(sig_c, 3), "left_right_normal_angle_deg": lr_angle and round(lr_angle, 1),
           "depth_source": "Depth Pro on original photo crop (EXIF focal), warped with the facade homography",
           "median_distance_m": round(medZ, 2), "plane_inliers": int(best_n), "wall_samples": int(len(W3)),
           "wall_noise_sigma_m": round(sigma, 3), "ppm_x": ppm_x and round(ppm_x, 2), "ppm_y": ppm_y and round(ppm_y, 2),
           "metric_ok": bool(ok), "focal_depthpro_px": round(f_dp, 1), "focal_exif_px": round(f, 1),
           "step": STEP, "profile_out": [None if not np.isfinite(v) else round(float(v), 3) for v in prof_out],
           "profile_in": [None if not np.isfinite(v) else round(float(v), 3) for v in prof_in]}
    jdump(res, os.path.join(d, "depth.json"))
    return res


def element_depth(d, x0, y0, x1, y1, cache={}):
    """Measured offset (m) of a rect-px box vs its surrounding wall ring; None if not above noise."""
    key = d
    if key not in cache:
        p = os.path.join(d, "depth.npz")
        if not os.path.exists(p):
            cache[key] = None
        else:
            z = np.load(p)
            cache[key] = (z["relief"].astype(np.float32), int(z["step"]))
    c = cache[key]
    if c is None:
        return None
    rel, st = c
    gx0, gx1, gy0, gy1 = int(x0 / st), int(math.ceil(x1 / st)), int(y0 / st), int(math.ceil(y1 / st))
    H, W = rel.shape
    gx0, gy0 = max(0, gx0), max(0, gy0); gx1, gy1 = min(W, gx1), min(H, gy1)
    if gx1 - gx0 < 3 or gy1 - gy0 < 3:
        return None
    mx, my = max(1, (gx1 - gx0) // 5), max(1, (gy1 - gy0) // 5)
    inner = rel[gy0 + my:gy1 - my, gx0 + mx:gx1 - mx]
    pad = max(2, int(0.25 * min(gx1 - gx0, gy1 - gy0)))
    R0, R1 = max(0, gy0 - pad), min(H, gy1 + pad)
    C0, C1 = max(0, gx0 - pad), min(W, gx1 + pad)
    ring = rel[R0:R1, C0:C1].copy()
    ring[gy0 - R0:gy1 - R0, gx0 - C0:gx1 - C0] = np.nan
    a, b = inner[np.isfinite(inner)], ring[np.isfinite(ring)]
    if len(a) < 6 or len(b) < 10:
        return None
    off = float(np.median(a) - np.median(b))
    noise = 1.4826 * float(np.median(np.abs(b - np.median(b))))
    return {"offset_m": round(off, 3), "noise_m": round(noise, 3), "significant": abs(off) > max(0.06, 2.5 * noise)}


if __name__ == "__main__":
    only = sys.argv[1:] or None
    for photo, bid, d in building_dirs(only):
        r = relief_for(photo, bid, d)
        if r:
            print(photo, bid, "Z~%.1fm" % r["median_distance_m"], "noise %.3f m" % r["wall_noise_sigma_m"],
                  "ppm x/y", r["ppm_x"], r["ppm_y"], "metric_ok", r["metric_ok"],
                  "f DP/EXIF %.0f/%.0f" % (r["focal_depthpro_px"], r["focal_exif_px"]), flush=True)

