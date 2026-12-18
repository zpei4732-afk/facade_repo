"""
v5 step 2b (note v5 section 3.1): building silhouette in the wide frame + staged inputs for the analysis.

Silhouette = sky (SAM) and depth decide what belongs to the building, not the hand-drawn quad:
  * above the old quad top: not sky, within -3 m .. +3 m of the facade plane, continuous upward from the wall
    (gaps < 0.4 m allowed: wires, lamp posts)  -> parapet ornaments, copings, water tanks, set-back roof storeys
  * beside the quad: closer than the wall by > 0.3 m and attached to the facade edge -> fins / cantilevered balconies
  * truncated only where the PHOTO border cuts the building, never where our frame did
Staged frame (same file names as v2, so analyze4 runs unchanged with FACADE_V5=1):
  x = the facade width (neighbours stay out), y = silhouette top .. ground.
  rect.jpg, rect.json (H shifted), stack.json (cuts shifted; the top band reaches the silhouette top; a set-back
  storey >= 2 m becomes A), inst.json / inst_extra.json (v2 instances shifted + new wide-frame ones above the old top
  and the new occluder classes), depth_rect.npz, depth.npz / depth.json (v2 relief_for), materials.json (v2 copy)
Writes also silhouette.json + silhouette.png (QA) per facade.

  python stage5.py [keys...]
"""
import os, sys, json, shutil
import numpy as np, cv2
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "v4"))
from common4 import *          # noqa
from common import ALIAS, SCORE_MIN       # v2
import facade_depth as FD                 # v2

DATA5 = os.path.join(ROOT, "v5", "data")
D2 = os.path.join(ROOT, "v2", "out")


def rle(m):
    f = m.flatten().astype(np.int8)
    d = np.diff(np.r_[0, f, 0])
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return np.c_[s, e - s].flatten().tolist()


def wide_masks(J, W, H, classes, score_min=SCORE_MIN):
    m = np.zeros((H, W), bool)
    for i in J["instances"]:
        c = ALIAS.get(i["cls"], i["cls"])
        if c in classes and i["score"] >= score_min:
            x, y, w, h = i["box"]
            mm = decode(i["rle"], w, h)
            m[y:y + h, x:x + w] |= mm[:max(0, H - y), :max(0, W - x)]
    return m


def sky_mask(wide, WI, valid):
    """SAM 'sky' alone also fires on pale facades: sky = SAM sky AND sky-coloured AND smooth, plus sky-coloured smooth
    regions connected to the top of the frame"""
    Hc, Wc = wide.shape[:2]
    sam = wide_masks(WI, Wc, Hc, {"sky"}, 0.4)
    hsv = cv2.cvtColor(wide, cv2.COLOR_RGB2HSV).astype(np.int16)
    col = (hsv[..., 2] > 140) & ((hsv[..., 1] < 45) | ((hsv[..., 0] > 95) & (hsv[..., 0] < 130) & (hsv[..., 1] < 140)))
    g = cv2.cvtColor(wide, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mu = cv2.blur(g, (15, 15)); sd = np.sqrt(np.maximum(0, cv2.blur(g * g, (15, 15)) - mu * mu))
    smooth = sd < 9
    cand = col & smooth & valid
    cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
    n, lb = cv2.connectedComponents(cand.astype(np.uint8), 8)
    top_ids = set(np.unique(lb[:max(4, Hc // 50)][cand[:max(4, Hc // 50)]])) - {0}
    # also regions touching an invalid (outside-photo) border at the top part of the canvas
    out = np.isin(lb, list(top_ids)) if top_ids else np.zeros_like(cand)
    return out | (sam & out.any() & cand & (np.arange(Hc)[:, None] < Hc * 0.35))


def points_3d(depth, Hw, f, full_wh, s=2):
    """canvas half-res grid -> camera-frame 3-D points (same model as v2 relief_for)"""
    gh, gw = depth.shape
    us, vs = np.meshgrid(np.arange(gw) * s + s / 2, np.arange(gh) * s + s / 2)
    q = np.linalg.inv(Hw) @ np.stack([us.ravel(), vs.ravel(), np.ones(us.size)])
    q = q[:2] / q[2]
    Wf, Hf = full_wh
    X = (q[0].reshape(us.shape) - Wf / 2) / f * depth
    Y = (q[1].reshape(us.shape) - Hf / 2) / f * depth
    return np.stack([X, Y, depth], -1)


def fit_plane(P):
    rng = np.random.default_rng(0)
    Ps = P[rng.choice(len(P), min(len(P), 30000), replace=False)]
    medZ = float(np.median(P[:, 2])); thr = max(0.05, 0.01 * medZ)
    best = (-1, None, None)
    for _ in range(400):
        a, b, c = Ps[rng.choice(len(Ps), 3, replace=False)]
        nv = np.cross(b - a, c - a)
        if np.linalg.norm(nv) < 1e-9:
            continue
        nv /= np.linalg.norm(nv)
        k = int((np.abs((Ps - a) @ nv) < thr).sum())
        if k > best[0]:
            best = (k, a, nv)
    inl = np.abs((P - best[1]) @ best[2]) < thr
    C = P[inl].mean(0)
    n = np.linalg.eigh(np.cov((P[inl] - C).T))[1][:, 0]
    if n @ (-C) < 0:
        n = -n
    return C, n


def run(key):
    photo, bid = key.split("/")
    d5 = os.path.join(DATA5, photo, bid); d2 = os.path.join(D2, photo, bid)
    WJ = jload(os.path.join(d5, "wide.json")); WI = jload(os.path.join(d5, "wide_inst.json"))
    Wc, Hc = WJ["size"]; ex_s, ex_t = WJ["ext_s"], WJ["ext_t"]; _, _, Wr, Hr = WJ["rect_box"]; ppm = WJ["px_per_m"]
    wide = np.asarray(Image.open(os.path.join(d5, "rect_wide.jpg")).convert("RGB"))
    valid = read_gray(os.path.join(d5, "wide_valid.png")) > 0
    Z = np.load(os.path.join(d5, "wide_depth.npz"))
    dep_fused = Z["depth"].astype(np.float32)
    dep = Z["depth_new"].astype(np.float32) if "depth_new" in Z.files else dep_fused   # one consistent pass for the silhouette
    f = float(Z["f_full"]); full_wh = tuple(int(v) for v in Z["full_size"])
    Hw = np.asarray(WJ["H_full_to_wide"])
    gh, gw = dep.shape
    half = lambda m: cv2.resize(m.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST).astype(bool)
    sky_full = sky_mask(wide, WI, valid)
    sky = half(sky_full)
    occ = half(wide_masks(WI, Wc, Hc, {"pole", "wire", "tree", "person", "street_sign", "vehicle"}))
    fx = half(wide_masks(WI, Wc, Hc, {"sign", "letters", "awning", "ac", "railing", "grille"}))
    elem = half(wide_masks(WI, Wc, Hc, set(ELEM) - {"sky"}))
    vh = half(valid)
    P = points_3d(dep, Hw, f, full_wh)
    ok = np.isfinite(dep) & vh
    # facade plane on the old rect box wall pixels
    a0, b0, a1, b1 = ex_s // 2, ex_t // 2, (ex_s + Wr) // 2, (ex_t + Hr) // 2
    box = np.zeros_like(ok); box[b0:b1, a0:a1] = True
    wall = box & ok & ~elem & ~sky & ~occ
    C, n = fit_plane(P[wall])
    dist = np.full(dep.shape, np.nan, np.float32)
    dist[ok] = (P[ok] - C) @ n                 # + = toward the camera / street
    medZ = float(np.median(P[wall][:, 2]))
    sky |= ok & (dep > 3.0 * medZ) & half(cv2.dilate(sky_full.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool))
    # ---- top: walk upward from the old top line, per column
    cand = vh & ok & ~sky & (dist > -3.0) & (dist < 3.0)
    passable = cand | (occ & ~sky)              # wires / posts / trees in front do not end the building
    gap = max(2, int(0.4 * ppm / 2))
    tops = np.full(a1 - a0, b0, int); hit_border = np.zeros(a1 - a0, bool)
    for j, c in enumerate(range(a0, a1)):
        y, last, miss = b0, b0, 0
        while y > 0:
            y -= 1
            if not vh[y, c]:
                hit_border[j] = last - y <= gap + 1; break
            if cand[y, c]:
                last, miss = y, 0
            elif passable[y, c]:
                miss = 0 if miss == 0 else miss       # occluder: neither extends nor breaks
            else:
                miss += 1
                if miss > gap:
                    break
        tops[j] = last
    # a feature on >= 10 % of the width counts; the outer 5 % columns touch the neighbours' roofs
    m5 = max(1, len(tops) // 20)
    ytop_h = int(np.percentile(tops[m5:-m5] if len(tops) > 4 * m5 else tops, 10))
    ytop = max(0, ytop_h * 2)
    trunc_top = bool(hit_border.mean() > 0.3)
    ext_h_m = (ex_t - ytop) / ppm
    ext_rows = slice(ytop_h, b0)
    ext_dist = dist[ext_rows, a0:a1][cand[ext_rows, a0:a1]]
    setback = float(np.median(ext_dist)) if ext_dist.size > 50 else 0.0
    # ---- sides: attached protrusions (> 0.3 m in front of the wall)
    sides = []
    near = vh & ok & ~sky & ~occ & ~fx & (dist > 0.3) & (dist < 3.0)
    for side, (c0, c1, edge) in {"left": (max(0, a0 - int(1.5 * ppm / 2)), a0 + 2, a0), "right": (a1 - 2, min(gw, a1 + int(1.5 * ppm / 2)), a1)}.items():
        m = np.zeros_like(near); m[b0:b1, c0:c1] = near[b0:b1, c0:c1]
        nl, lb, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
        for i in range(1, nl):
            x, y, w, h, a = st[i]
            touch = (lb[y:y + h, max(0, edge - 2):edge + 2] == i).any(1).mean()
            if a * 4 / ppm ** 2 < 0.2 or touch < 0.3 or h * 2 / ppm < 0.3:
                continue
            out = (edge - x) if side == "left" else (x + w - edge)
            if out * 2 / ppm < 0.15:
                continue
            # a neighbour's facade standing a little forward continues past the search window: not a protrusion
            if (side == "left" and x <= c0 + 1) or (side == "right" and x + w >= c1 - 1):
                continue
            if h * 2 > 0.6 * Hr:
                continue
            sides.append({"side": side, "x_m": round(((x * 2) - ex_s) / ppm, 2), "w_m": round(w * 2 / ppm, 2),
                          "y_m": round(((ex_t + Hr) - (y + h) * 2) / ppm, 2), "h_m": round(h * 2 / ppm, 2),
                          "depth_m": round(float(np.nanmedian(dist[lb == i])), 2)})
    # ---- staged frame
    ST = jload(os.path.join(d2, "stack.json"))
    ycut = min(ex_t, ytop)
    e = ex_t - ycut
    Hs = Hr + e
    roof_y = ST.get("roof_y")
    new_A = False
    roofm = half(wide_masks(WI, Wc, Hc, {"roof_add"}, 0.4))[ytop_h:b0, a0:a1]
    roof_share = float(roofm.mean()) if roofm.size else 0.0
    if roof_y is None and ext_h_m >= 2.0 and (setback < -0.4 or roof_share > 0.25):
        new_A = True
    st5 = json.loads(json.dumps(ST))
    st5["size"] = [Wr, Hs]
    topm = min(st5["modules"], key=lambda m: m["y0"])
    for m in st5["modules"]:
        m["y0"] += e; m["y1"] += e
    if roof_y is not None:
        st5["roof_y"] = roof_y + e
    elif new_A:
        st5["roof_y"] = e
    else:
        topm["y0"] = 0                          # the top band now reaches the silhouette top
    st5["cuts"] = [c + e for c in ST.get("cuts", [])]
    st5["bands"] = [[a + e, b + e] for a, b in ST.get("bands", [])]
    st5["v5_shift_px"] = e
    dst = os.path.join(d5)
    Image.fromarray(wide[ycut:ex_t + Hr, ex_s:ex_s + Wr]).save(os.path.join(dst, "rect.jpg"), quality=93)
    R = jload(os.path.join(d2, "rect.json"))
    Ts = np.array([[1, 0, -ex_s], [0, 1, -ycut], [0, 0, 1.0]])
    R["H_full_to_rect"] = (Ts @ Hw).tolist(); R["size"] = [Wr, Hs]; R["v5"] = {"shift_y": e, "wide_box": [ex_s, ycut, Wr, Hs]}
    jdump(R, os.path.join(dst, "rect.json"))
    jdump(st5, os.path.join(dst, "stack.json"))
    for fn in ("facade.json", "materials.json"):
        if os.path.exists(os.path.join(d2, fn)):
            shutil.copy(os.path.join(d2, fn), os.path.join(dst, fn))
    # instances: v2 shifted by e + wide-frame ones (above the old top, or of the new classes)
    newcls = {"sky", "pole", "wire", "person", "street_sign", "water_tank"}
    for fn, extra in (("inst.json", False), ("inst_extra.json", True)):
        out = []
        p = os.path.join(d2, fn)
        if os.path.exists(p):
            for i in json.load(open(p))["instances"]:
                i = dict(i); x, y, w, h = i["box"]; i["box"] = [x, y + e, w, h]; out.append(i)
        if not extra:
            # sky = the validated mask (colour + smoothness), not raw SAM 'sky' (it also fires on pale walls)
            skc = sky_full[ycut:ex_t + Hr, ex_s:ex_s + Wr]
            if skc.sum() > 50:
                ys_, xs_ = np.where(skc)
                bx0, by0, bx1, by1 = xs_.min(), ys_.min(), xs_.max() + 1, ys_.max() + 1
                out.append({"cls": "sky", "prompt": "sky (validated)", "score": 1.0, "cut": False,
                            "box": [int(bx0), int(by0), int(bx1 - bx0), int(by1 - by0)], "rle": rle(skc[by0:by1, bx0:bx1]), "v5": True})
        for i in WI["instances"]:
            if bool(i.get("extra")) != extra or i["cls"] == "sky":
                continue
            x, y, w, h = i["box"]
            xs, ys = x - ex_s, y - ycut
            above = max(0, min(ys + h, e) - max(ys, 0)) / max(1, h)
            if i["cls"] not in newcls and above < 0.5:
                continue
            m = decode(i["rle"], w, h)
            cx0, cy0 = max(0, -xs), max(0, -ys)
            cx1, cy1 = min(w, Wr - xs), min(h, Hs - ys)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            mm = m[cy0:cy1, cx0:cx1]
            if mm.sum() < 20:
                continue
            out.append({"cls": i["cls"], "prompt": i["prompt"], "score": i["score"], "cut": i["cut"],
                        "box": [int(xs + cx0), int(ys + cy0), int(cx1 - cx0), int(cy1 - cy0)], "rle": rle(mm), "v5": True})
        json.dump({"size": [Wr, Hs], "instances": out}, open(os.path.join(dst, fn), "w"))
    # depth (half res) for the staged frame
    dz = dep_fused[ycut // 2:ycut // 2 + Hs // 2, ex_s // 2:ex_s // 2 + Wr // 2]
    np.savez_compressed(os.path.join(dst, "depth_rect.npz"), depth=dz.astype(np.float16), scale=0.5, f_full=f,
                        crop=Z["crop"], focal_dp_crop=Z["focal_dp_crop"], full_size=Z["full_size"])
    FD.relief_for(photo, bid, dst)
    # silhouette record (metres; x from facade left, y up from the rect bottom = ground line of the annotation)
    prof = [round(((ex_t + Hr) - t * 2) / ppm, 2) for t in tops[::max(1, len(tops) // 60)]]
    S = {"top_m": round((ex_t + Hr - ytop) / ppm, 2), "old_top_m": round(Hr / ppm, 2), "extension_m": round(ext_h_m, 2),
         "extension_setback_m": round(setback, 2), "new_A": new_A, "roof_add_share": round(roof_share, 2),
         "top_reaches_canvas": bool(ytop_h <= 1 and not trunc_top), "truncated_top_by_photo": trunc_top,
         "top_profile_m": prof, "side_protrusions": sides, "plane_distance_m": round(medZ, 1),
         "frame": {"shift_y": e, "ycut_wide": ycut, "ext_s": ex_s, "size": [Wr, Hs]}}
    jdump(S, os.path.join(dst, "silhouette.json"))
    # QA: wide image, sky tint, old box (red), staged frame (green), top profile (yellow), side protrusions (cyan)
    qa = wide.copy()
    sk = cv2.resize(sky.astype(np.uint8), (Wc, Hc), interpolation=cv2.INTER_NEAREST).astype(bool)
    qa[sk] = (qa[sk] * 0.5 + np.array([60, 120, 255]) * 0.5).astype(np.uint8)
    im = Image.fromarray(qa); dr = ImageDraw.Draw(im)
    dr.rectangle([ex_s, ex_t, ex_s + Wr, ex_t + Hr], outline=(255, 0, 0), width=6)
    dr.rectangle([ex_s, ycut, ex_s + Wr, ex_t + Hr], outline=(0, 220, 0), width=6)
    dr.line([(a0 * 2 + j * 2, t * 2) for j, t in enumerate(tops)], fill=(255, 230, 0), width=5)
    for sp in sides:
        x0 = ex_s + sp["x_m"] * ppm; y1 = ex_t + Hr - sp["y_m"] * ppm
        dr.rectangle([x0, y1 - sp["h_m"] * ppm, x0 + sp["w_m"] * ppm, y1], outline=(0, 255, 255), width=5)
    im.thumbnail((1400, 1400)); im.save(os.path.join(dst, "silhouette.jpg"), quality=85)
    return S


if __name__ == "__main__":
    keys = sys.argv[1:] or [os.path.relpath(r, DATA5).replace(os.sep, "/") for r, _, fs in os.walk(DATA5) if "wide_inst.json" in fs]
    for k in keys:
        try:
            S = run(k)
            print(k, "top +%.2f m" % S["extension_m"], "setback %.2f" % S["extension_setback_m"], "A" if S["new_A"] else "",
                  "trunc" if S["truncated_top_by_photo"] else "", "sides", len(S["side_protrusions"]), flush=True)
        except Exception as ex:
            import traceback; traceback.print_exc(); print("FAILED", k, ex)
