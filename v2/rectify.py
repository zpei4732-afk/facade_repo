"""
v2 step 1 - metric facade rectification.

For each annotated building:
  * K from EXIF 35mm-equivalent focal length
  * vertical + horizontal vanishing points refined from LSD segments inside the annotated quad
    (quad edges only give the initial guess)
  * virtual-camera rotation H = K R K^-1 so the facade plane faces the camera -> true aspect ratio
  * crop to the transformed quad, edges snapped to the strongest nearby structural line
Writes v2/out/<photo>/<id>/rect.jpg + rect.json (H, size, quality metrics)
"""
import os, sys, json, glob, math
import numpy as np, cv2
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
import sys as _s; _s.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import repo_config as cfg  # noqa: E402
SRC = cfg.PHOTOS
OUT = os.path.join(HERE, "out")
META = json.load(open(os.path.join(ROOT, "previews", "_meta.json"), encoding="utf-8"))
WORK = 2000      # long side used for line detection
OUTMAX = 2400    # long side of rectified output


def load_ann():
    ann = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "annotations", "batch*.json"))):
        ann.update(json.load(open(f, encoding="utf-8")))
    return ann


def focal_px(path, W, H):
    ex = Image.open(path).getexif().get_ifd(0x8769)
    f35 = ex.get(0xA405) or 28
    return f35 / 43.2666 * math.hypot(W, H), f35


def hline(p, q):
    return np.cross([p[0], p[1], 1.0], [q[0], q[1], 1.0])


def refine_vp(segs, vp0, ang_tol=6.0, iters=4):
    """segs Nx4 (x1,y1,x2,y2). Returns refined homogeneous VP and inlier mask."""
    P1 = np.c_[segs[:, :2], np.ones(len(segs))]
    P2 = np.c_[segs[:, 2:], np.ones(len(segs))]
    L = np.cross(P1, P2)
    L /= np.linalg.norm(L[:, :2], axis=1, keepdims=True) + 1e-12
    mid = (segs[:, :2] + segs[:, 2:]) / 2
    d = segs[:, 2:] - segs[:, :2]
    length = np.linalg.norm(d, axis=1)
    d /= length[:, None] + 1e-12
    vp = np.asarray(vp0, float)
    tol = ang_tol
    inl = np.zeros(len(segs), bool)
    for _ in range(iters):
        if abs(vp[2]) > 1e-9:
            dirv = vp[:2] / vp[2] - mid
        else:
            dirv = np.tile(vp[:2], (len(mid), 1))
        dirv /= np.linalg.norm(dirv, axis=1, keepdims=True) + 1e-12
        cosang = np.abs((d * dirv).sum(1))
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        inl = ang < tol
        if inl.sum() < 4:
            break
        A = L[inl] * np.sqrt(length[inl])[:, None]
        _, _, Vt = np.linalg.svd(A)
        vp = Vt[-1]
        tol = max(1.5, tol * 0.6)
    return vp / (np.linalg.norm(vp) + 1e-12), inl, length


def edge_pt(p0, p1, y):
    if abs(p1[1] - p0[1]) < 1e-6:
        return [p0[0], y]
    t = (y - p0[1]) / (p1[1] - p0[1])
    return [p0[0] + t * (p1[0] - p0[0]), y]


def extended_quad(b):
    TL, TR, BR, BL = b["quad"]
    zs = [z for k, z in b["zones"].items() if isinstance(z, list)]
    lt = min([TL[1]] + [z[0] for z in zs]); lb = max([BL[1]] + [z[2] for z in zs])
    rt = min([TR[1]] + [z[1] for z in zs]); rb = max([BR[1]] + [z[3] for z in zs])
    return np.array([edge_pt(TL, BL, lt), edge_pt(TR, BR, rt), edge_pt(TR, BR, rb), edge_pt(TL, BL, lb)], float)


def apply(H, pts):
    p = np.asarray(pts, float).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, H).reshape(-1, 2)


def snap_edge(prof, guess, win):
    lo, hi = max(0, int(guess - win)), min(len(prof) - 1, int(guess + win))
    if hi <= lo:
        return guess
    seg = prof[lo:hi + 1]
    i = int(np.argmax(seg))
    # only snap if the peak is clearly stronger than the local median
    if seg[i] > 2.0 * (np.median(seg) + 1e-6):
        return lo + i
    return guess


def rectify_building(key, b, img_full, fpx_full, out_dir):
    Hf, Wf = img_full.shape[:2]
    s = WORK / max(Wf, Hf)
    img = cv2.resize(img_full, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    f = fpx_full * s
    K = np.array([[f, 0, img.shape[1] / 2], [0, f, img.shape[0] / 2], [0, 0, 1.0]])
    Kinv = np.linalg.inv(K)
    q = extended_quad(b) / META[key]["scale"] * s  # TL TR BR BL in work px

    # region of interest: quad grown by 6 %
    c = q.mean(0)
    qg = c + (q - c) * 1.06
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [qg.round().astype(np.int32)], 1)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    segs = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    segs = segs.reshape(-1, 4) if segs is not None else np.zeros((0, 4))
    mid = ((segs[:, :2] + segs[:, 2:]) / 2).round().astype(int)
    ok = (mid[:, 0] >= 0) & (mid[:, 1] >= 0) & (mid[:, 0] < img.shape[1]) & (mid[:, 1] < img.shape[0])
    segs, mid = segs[ok], mid[ok]
    inside = mask[mid[:, 1], mid[:, 0]] > 0
    lens = np.linalg.norm(segs[:, 2:] - segs[:, :2], axis=1)
    segs = segs[inside & (lens > max(20, 0.02 * WORK))]

    vv0 = np.cross(hline(q[0], q[3]), hline(q[1], q[2]))  # left x right edge
    vh0 = np.cross(hline(q[0], q[1]), hline(q[3], q[2]))  # top x bottom edge
    vv, inl_v, ln = refine_vp(segs, vv0)
    vh, inl_h, _ = refine_vp(segs, vh0)
    used = "lines"
    # sanity: if too few support lines, fall back to quad VPs
    if inl_v.sum() < 6:
        vv = vv0 / np.linalg.norm(vv0); used = "quad-v"
    if inl_h.sum() < 6:
        vh = vh0 / np.linalg.norm(vh0); used = used + "+quad-h" if used != "lines" else "quad-h"

    dv = Kinv @ vv; dv /= np.linalg.norm(dv)
    dh = Kinv @ vh; dh /= np.linalg.norm(dh)
    if dv[1] < 0: dv = -dv
    if dh[0] < 0: dh = -dh
    ortho_err = abs(90 - math.degrees(math.acos(abs(np.clip(dv @ dh, -1, 1)))))
    rx = dh
    ry = dv - (dv @ rx) * rx; ry /= np.linalg.norm(ry)
    rz = np.cross(rx, ry)
    R = np.stack([rx, ry, rz])
    Hrot = K @ R @ Kinv  # work px -> rotated view (same K)
    qr = apply(Hrot, q)
    # bounding box of rotated quad -> translate & scale into output canvas
    x0, y0 = qr.min(0); x1, y1 = qr.max(0)
    sc = OUTMAX / max(x1 - x0, y1 - y0)
    T = np.array([[sc, 0, -x0 * sc], [0, sc, -y0 * sc], [0, 0, 1.0]])
    S = np.diag([s, s, 1.0])  # full -> work
    Hfull = T @ Hrot @ S
    Wo, Ho = int(round((x1 - x0) * sc)), int(round((y1 - y0) * sc))
    rect = cv2.warpPerspective(img_full, Hfull, (Wo, Ho), flags=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    qo = apply(T, qr)  # quad in output px (not exactly a rectangle: annotation noise)

    # crop = mean of corresponding edges, then snap to strongest structural line nearby
    L, Rr = (qo[0, 0] + qo[3, 0]) / 2, (qo[1, 0] + qo[2, 0]) / 2
    Tp, Bt = (qo[0, 1] + qo[1, 1]) / 2, (qo[2, 1] + qo[3, 1]) / 2
    g = cv2.cvtColor(rect, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
    yy0, yy1 = int(max(0, Tp)), int(min(Ho, Bt))
    xx0, xx1 = int(max(0, L)), int(min(Wo, Rr))
    colprof = gx[yy0:yy1].mean(0) if yy1 > yy0 else np.zeros(Wo)
    rowprof = gy[:, xx0:xx1].mean(1) if xx1 > xx0 else np.zeros(Ho)
    wwin, hwin = 0.025 * (Rr - L), 0.02 * (Bt - Tp)
    L2, R2 = snap_edge(colprof, L, wwin), snap_edge(colprof, Rr, wwin)
    T2 = snap_edge(rowprof, Tp, hwin)
    B2 = Bt  # ground line: keep annotation (sidewalk/vehicles make edges unreliable)
    cx0, cx1, cy0, cy1 = int(round(L2)), int(round(R2)), int(round(T2)), int(round(B2))
    cx0, cy0 = max(0, cx0), max(0, cy0)
    cx1, cy1 = min(Wo, cx1), min(Ho, cy1)
    if ortho_err > 4.0 or cx1 - cx0 < 50 or cy1 - cy0 < 50:
        # inconsistent vanishing points -> plain 4-point homography of the annotated quad
        qf = q / s
        w = (np.linalg.norm(qf[1] - qf[0]) + np.linalg.norm(qf[2] - qf[3])) / 2
        h = (np.linalg.norm(qf[3] - qf[0]) + np.linalg.norm(qf[2] - qf[1])) / 2
        k = OUTMAX / max(w, h)
        Wo, Ho = int(w * k), int(h * k)
        Hfull = cv2.getPerspectiveTransform(qf.astype(np.float32), np.float32([[0, 0], [Wo - 1, 0], [Wo - 1, Ho - 1], [0, Ho - 1]]))
        rect = cv2.warpPerspective(img_full, Hfull, (Wo, Ho), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        cx0, cy0, cx1, cy1 = 0, 0, Wo, Ho
        used = "fallback-quad"
    crop = rect[cy0:cy1, cx0:cx1]
    Hcrop = np.array([[1, 0, -cx0], [0, 1, -cy0], [0, 0, 1.0]]) @ Hfull
    os.makedirs(out_dir, exist_ok=True)
    Image.fromarray(crop).save(os.path.join(out_dir, "rect.jpg"), quality=92)
    meta = {"photo": key, "id": b["id"], "H_full_to_rect": Hcrop.tolist(), "size": [crop.shape[1], crop.shape[0]],
            "vp_source": used, "n_vert_lines": int(inl_v.sum()), "n_horiz_lines": int(inl_h.sum()),
            "ortho_err_deg": round(ortho_err, 2),
            "quad_residual_px": round(float(np.abs(np.r_[qo[0, 0] - qo[3, 0], qo[1, 0] - qo[2, 0], qo[0, 1] - qo[1, 1], qo[3, 1] - qo[2, 1]]).mean()), 1),
            "snap": {"L": round(L2 - L, 1), "R": round(R2 - Rr, 1), "T": round(T2 - Tp, 1)}}
    json.dump(meta, open(os.path.join(out_dir, "rect.json"), "w", encoding="utf-8"), indent=1)
    return meta


def main(only=None):
    ann = load_ann()
    for key, info in ann.items():
        if only and key not in only:
            continue
        m = META[key]
        path = os.path.join(SRC, m["file"])
        img = np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
        fpx, f35 = focal_px(path, img.shape[1], img.shape[0])
        for b in info["buildings"]:
            r = rectify_building(key, b, img, fpx, os.path.join(OUT, key, b["id"]))
            print(key, b["id"], r["size"], r["vp_source"], "v/h lines", r["n_vert_lines"], r["n_horiz_lines"],
                  "ortho", r["ortho_err_deg"], "quadres", r["quad_residual_px"], r["snap"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or None)
