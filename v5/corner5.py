"""
v5 step 6 (note v5 section 6): corner detection in the wide frame + shared floor slabs for corner faces.

  python corner5.py detect [keys...]   -> v5/data/<key>/corner.json + corner.jpg, v5/corner_eval.json (8 marked
                                          corners = positives, 10 non-corner facades = negatives)
  python corner5.py share <side_key>   -> rewrite the side face's staged stack.json from the MAIN face's v5 bands
                                          (same slab heights in metres, same roles) before analysing the side face

Three cues per side of the facade (any two -> corner):
  1 vanishing lines: in the rectified main face, its own horizontals are level; the other face's horizontals are
    sloped (another vanishing point). Split column where the share of sloped line length jumps.
  2 depth: distance to the main wall plane along x; flat on the main face, falling away past the fold.
    Shape of the fall-off: immediate & steep = right angle, moderate over < 1.5 m = chamfer, gradually
    steepening = curved (radius ~ width of the bend).
  3 floor lines continue across the fold: level segments ending at the fold meet sloped ones starting there.
"""
import os, sys, json
import numpy as np, cv2
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "v4"))
from common4 import *          # noqa
from common import ALIAS
import stage5 as S5

DATA5 = os.path.join(ROOT, "v5", "data")


def lsd(gray):
    segs = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    return segs.reshape(-1, 4) if segs is not None else np.zeros((0, 4))


def detect(key):
    d5 = os.path.join(DATA5, *key.split("/"))
    WJ = jload(os.path.join(d5, "wide.json")); WI = jload(os.path.join(d5, "wide_inst.json"))
    Wc, Hc = WJ["size"]; ex_s, ex_t = WJ["ext_s"], WJ["ext_t"]; _, _, Wr, Hr = WJ["rect_box"]; ppm = WJ["px_per_m"]
    wide = np.asarray(Image.open(os.path.join(d5, "rect_wide.jpg")).convert("RGB"))
    valid = read_gray(os.path.join(d5, "wide_valid.png")) > 0
    sky = S5.sky_mask(wide, WI, valid)
    occ = S5.wide_masks(WI, Wc, Hc, {"pole", "wire", "tree", "person", "street_sign", "vehicle", "sign", "letters", "awning"})
    # ---- cue 1: line slopes per column (facade rows only)
    g = cv2.cvtColor(wide, cv2.COLOR_RGB2GRAY)
    segs = lsd(g)
    d = segs[:, 2:] - segs[:, :2]
    ln = np.hypot(d[:, 0], d[:, 1])
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    ang = (ang + 90) % 180 - 90                       # (-90, 90]
    mid = (segs[:, :2] + segs[:, 2:]) / 2
    rows_ok = (mid[:, 1] > ex_t) & (mid[:, 1] < ex_t + Hr)
    mi = mid.astype(int).clip(0, [Wc - 1, Hc - 1])
    clean_px = ~sky[mi[:, 1], mi[:, 0]] & ~occ[mi[:, 1], mi[:, 0]]
    keep = rows_ok & clean_px & (ln > max(25, 0.15 * ppm)) & (np.abs(ang) < 60)
    level = keep & (np.abs(ang) < 1.5)
    slop = keep & (np.abs(ang) >= 3)
    nb = max(8, Wc // 24)
    edges = np.linspace(0, Wc, nb + 1)
    hl = np.zeros(nb); sl = np.zeros(nb); sgn = np.zeros(nb)
    for i in range(nb):
        inb = (mid[:, 0] >= edges[i]) & (mid[:, 0] < edges[i + 1])
        hl[i] = ln[inb & level].sum(); sl[i] = ln[inb & slop].sum(); sgn[i] = (ln * np.sign(ang))[inb & slop].sum()
    frac = sl / np.maximum(1, hl + sl)
    # ---- cue 2: distance to the main wall plane along x
    Z = np.load(os.path.join(d5, "wide_depth.npz"))
    dep = (Z["depth_new"] if "depth_new" in Z.files else Z["depth"]).astype(np.float32)
    gh, gw = dep.shape
    P = S5.points_3d(dep, np.asarray(WJ["H_full_to_wide"]), float(Z["f_full"]), tuple(int(v) for v in Z["full_size"]))
    half = lambda m: cv2.resize(m.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST).astype(bool)
    skh, och, vh = half(sky), half(occ), half(valid)
    ok = np.isfinite(dep) & vh & ~skh
    a0, b0, a1, b1 = ex_s // 2, ex_t // 2, (ex_s + Wr) // 2, (ex_t + Hr) // 2
    wall = np.zeros_like(ok); wall[b0:b1, a0 + (a1 - a0) // 5:a1 - (a1 - a0) // 5] = True   # middle 60 % = main face
    wall &= ok & ~och
    C, n = S5.fit_plane(P[wall])
    dist = np.full(dep.shape, np.nan, np.float32); dist[ok] = (P[ok] - C) @ n
    medZ = float(np.median(P[wall][:, 2]))
    band = np.zeros_like(ok); band[b0 + (b1 - b0) // 10:b1 - (b1 - b0) // 6] = True   # facade rows, no street level
    dd = np.where(band & ok & ~och & (dep < 2.5 * medZ), dist, np.nan)
    prof = np.array([np.nanmedian(dd[:, c]) if np.isfinite(dd[:, c]).sum() > 0.15 * (b1 - b0) else np.nan for c in range(gw)])
    xm = (np.arange(gw) * 2 - ex_s) / ppm             # metres from the facade's left edge
    Wm = Wr / ppm
    res = {"key": key, "sides": {}}
    for side in ("left", "right"):
        if side == "left":
            rng = (xm >= -1.5) & (xm <= 1.0)
        else:
            rng = (xm >= Wm - 1.0) & (xm <= Wm + 1.5)
        # ---- cue 1 decides WHERE: split of the line-slope share (outer = other face, inner = this face)
        bw = Wc / nb
        bins_m = (np.arange(nb) * bw + bw / 2 - ex_s) / ppm
        cand = [i for i in range(1, nb - 1) if (rng[np.clip(int((i * bw) / 2), 0, gw - 1)])]
        win = max(2, int(2.5 * ppm / bw))           # 2.5 m windows
        best1 = None
        for i in cand:
            o_sl, o_hl = (sl[max(0, i - win):i].sum(), hl[max(0, i - win):i].sum()) if side == "left" else (sl[i:i + win].sum(), hl[i:i + win].sum())
            i_sl, i_hl = (sl[i:i + win].sum(), hl[i:i + win].sum()) if side == "left" else (sl[max(0, i - win):i].sum(), hl[max(0, i - win):i].sum())
            if o_sl + o_hl < 0.8 * ppm or i_sl + i_hl < 0.8 * ppm:
                continue
            s1 = o_sl / (o_sl + o_hl) - i_sl / (i_sl + i_hl)
            if best1 is None or s1 > best1[0]:
                best1 = (s1, i, o_sl / (o_sl + o_hl), i_sl / (i_sl + i_hl), o_sl)
        cols = np.where(rng & np.isfinite(prof))[0]
        if best1 is not None and best1[0] > 0.35:
            cue1 = True
            xf = int(best1[1] * bw)                  # fold column (canvas px)
        else:
            cue1 = False
            # no line evidence: the edge of the quad is where a fold would be
            xf = ex_s if side == "left" else ex_s + Wr
        c = int(np.clip(xf // 2, 0, gw - 1))
        fold_m = float((xf - ex_s) / ppm)
        # ---- cue 2 at the fold: the outer side recedes from the main plane
        span = int(2.0 * ppm / 2)
        if side == "left":
            inner, outer = prof[c:c + span], prof[max(0, c - span):c][::-1]
        else:
            inner, outer = prof[max(0, c - span):c], prof[c:c + span]
        fin = np.isfinite(outer)
        xo = (np.arange(len(outer)) * 2 / ppm)[fin]; outer = outer[fin]
        inner = inner[np.isfinite(inner)]
        if len(outer) < 6 or len(inner) < 6:
            res["sides"][side] = {"corner": False, "fold_m": round(fold_m, 2), "why": "no depth on one side", "type": None,
                                  "cues": {"vanishing_lines": cue1, "depth": False, "floor_lines": False}}
            continue
        rel_o = outer - float(np.median(inner))
        sl_ = float(np.polyfit(xo, rel_o, 1)[0])
        q = np.polyfit(xo, rel_o, 2)
        k5 = xo <= 0.5
        slope0 = float(-np.polyfit(xo[k5], rel_o[k5], 1)[0]) if k5.sum() >= 3 else -sl_
        curv = float(-q[0])
        steep = -sl_
        cue2 = steep > 0.3 and float(np.percentile(rel_o, 20)) < -0.4
        # ---- type from how the line angle grows away from the fold (depth is too smooth at the edge):
        # jumps at once = right angle; ramps over > 0.6 m = curved (radius ~ ramp length); plateau then jump = chamfer
        sgn_out = -1 if side == "left" else 1
        dpos = (mid[:, 0] - xf) * sgn_out / ppm
        famask = keep & (dpos > 0) & (dpos < 4.0)
        step_m = 0.25
        prof_a = []
        for j in range(16):
            mk = famask & (dpos >= j * step_m) & (dpos < (j + 1) * step_m)
            prof_a.append(float(np.average(np.abs(ang[mk]), weights=ln[mk])) if ln[mk].sum() > 0.3 * ppm else np.nan)
        pa = np.array(prof_a)
        ctype, radius = None, None
        if np.isfinite(pa).sum() >= 4:
            a_fin = float(np.nanmedian(pa[8:])) if np.isfinite(pa[8:]).sum() >= 2 else float(np.nanmax(pa))
            if a_fin > 2.5:
                reach = next((j for j in range(16) if np.isfinite(pa[j]) and pa[j] >= 0.7 * a_fin), 16)
                mid_ = [j for j in range(reach) if np.isfinite(pa[j]) and 0.25 * a_fin <= pa[j] < 0.7 * a_fin]
                if reach * step_m <= 0.8:
                    ctype = "right"
                elif len(mid_) >= 3 and np.nanstd(pa[mid_]) < 0.15 * a_fin:
                    ctype = "chamfer"
                else:
                    ctype, radius = "curved", round(min(4.0, reach * step_m), 2)
        out_b = np.array([best1[2]]) if best1 else np.array([0.0]); in_b = np.array([best1[3]]) if best1 else np.array([0.0])
        # cue 3: level segments ending near the fold meet sloped segments starting there at the same height
        tol = 0.5 * ppm
        if side == "left":
            lv = level & (np.abs(np.minimum(segs[:, 0], segs[:, 2]) - xf) < tol)
            sp = slop & (np.abs(np.maximum(segs[:, 0], segs[:, 2]) - xf) < tol)
        else:
            lv = level & (np.abs(np.maximum(segs[:, 0], segs[:, 2]) - xf) < tol)
            sp = slop & (np.abs(np.minimum(segs[:, 0], segs[:, 2]) - xf) < tol)

        def y_at(s):
            x0, y0, x1, y1 = s
            return y0 + (xf - x0) * (y1 - y0) / (x1 - x0 + 1e-9)
        ylv = np.array([y_at(s) for s in segs[lv]]); ysp = np.array([y_at(s) for s in segs[sp]])
        match = int(sum(np.any(np.abs(ysp - y) < 0.15 * ppm) for y in ylv)) if len(ylv) and len(ysp) else 0
        # the same building continues round the corner: most level lines ending at the fold find a partner
        mfrac = match / max(1, len(ylv))
        cue3 = match >= 4 and mfrac >= 0.5
        votes = int(cue1) + int(cue2) + int(cue3)
        res["sides"][side] = {"corner": votes >= 2, "fold_m": round(fold_m, 2), "type": ctype if votes >= 2 else None,
                              "radius_m": radius if votes >= 2 else None,
                              "cues": {"vanishing_lines": cue1, "depth": bool(cue2), "floor_lines": cue3},
                              "values": {"slope_out": round(float(steep), 2), "slope_at_fold": round(float(slope0), 2),
                                         "curvature": round(float(curv), 2), "sloped_share_out": round(float(out_b.mean()) if len(out_b) else 0, 2),
                                         "sloped_share_in": round(float(in_b.mean()) if len(in_b) else 0, 2), "line_matches": match,
                                         "line_match_frac": round(mfrac, 2),
                                         "angle_profile_deg": [None if not np.isfinite(v) else round(v, 1) for v in pa]}}
    jdump(res, os.path.join(d5, "corner.json"))
    # QA
    im = Image.fromarray(wide.copy()); dr = ImageDraw.Draw(im)
    for s in segs[level]:
        dr.line(list(s), fill=(0, 200, 0), width=3)
    for s in segs[slop]:
        dr.line(list(s), fill=(255, 0, 200), width=3)
    dr.rectangle([ex_s, ex_t, ex_s + Wr, ex_t + Hr], outline=(255, 0, 0), width=5)
    for side, r in res["sides"].items():
        if "fold_m" in r:
            x = ex_s + r["fold_m"] * ppm
            dr.line([x, 0, x, Hc], fill=(255, 255, 0) if r["corner"] else (120, 120, 120), width=8)
            dr.text((x + 10, 40 + (0 if side == "left" else 60)), f"{side}: {r['type'] or 'no'} {r['cues']}", fill=(255, 255, 0))
    im.thumbnail((1400, 1400)); im.save(os.path.join(d5, "corner.jpg"), quality=85)
    return res


def evaluate():
    ann = {}
    import glob
    for f in sorted(glob.glob(os.path.join(ROOT, "annotations", "batch*.json"))):
        for k, v in json.load(open(f, encoding="utf-8")).items():
            for b in v["buildings"]:
                if b.get("corner_of"):
                    ann[f"{k}/{b['corner_of']}"] = {"side": b.get("side"), "curved": bool(b.get("curved_corner"))}
    rows = []
    for k in CORNER_POS + CORNER_NEG:
        p = os.path.join(DATA5, *k.split("/"), "corner.json")
        if not os.path.exists(p):
            rows.append({"key": k, "missing": True}); continue
        r = jload(p)
        truth = ann.get(k)
        det = {s: v for s, v in r["sides"].items() if v.get("corner")}
        R = jload(os.path.join(DATA5, *k.split("/"), "wide.json"))
        Wm = R["rect_box"][2] / R["px_per_m"]
        row = {"key": k, "truth": truth, "detected": {s: (v["type"], v["fold_m"]) for s, v in det.items()}}
        if truth:
            s = truth["side"]
            v = r["sides"].get(s, {})
            row["hit"] = bool(v.get("corner"))
            row["fold_err_m"] = round(abs(v.get("fold_m", 99) - (0.0 if s == "left" else Wm)), 2) if v.get("corner") else None
            row["type_ok"] = (v.get("type") == ("curved" if truth["curved"] else "right")) if v.get("corner") else False
            row["false_other_side"] = any(ss != s for ss in det)
        else:
            row["false_pos"] = bool(det)
        rows.append(row)
    pos = [r for r in rows if r.get("truth")]; neg = [r for r in rows if "false_pos" in r]
    summ = {"recall": f"{sum(r['hit'] for r in pos)}/{len(pos)}",
            "fold_err_ok(<0.3m)": f"{sum(1 for r in pos if r.get('fold_err_m') is not None and r['fold_err_m'] < 0.3)}/{len(pos)}",
            "type_ok": f"{sum(r['type_ok'] for r in pos)}/{len(pos)}",
            "false_pos": f"{sum(r['false_pos'] for r in neg)}/{len(neg)}"}
    jdump({"summary": summ, "rows": rows}, os.path.join(ROOT, "v5", "corner_eval.json"))
    return summ, rows


def share(side_key):
    """side face uses the main face's slab heights and roles (metres above the ground line)"""
    photo, sid = side_key.split("/")
    FA = jload(os.path.join(DATA5, photo, sid, "facade.json"))
    main = (FA.get("corner") or {}).get("main")
    if not main:
        return None
    BM = jload(os.path.join(ROOT, "v5", "out", photo, main, "building.json"))
    STm = jload(os.path.join(DATA5, photo, main, "stack.json"))
    Hm_ = STm["size"][1]; ppm_m = BM["px_per_m"]
    st = jload(os.path.join(DATA5, photo, sid, "stack.json"))
    Hs_ = st["size"][1]; ppm_s = float(FA["px_per_m"])
    to_s = lambda y: int(round(Hs_ - (Hm_ - y) / ppm_m * ppm_s))
    mods = []
    for b in BM["bands_px"]:
        if b["role"] == "A":
            continue
        y0, y1 = max(0, to_s(b["y0"])), min(Hs_, to_s(b["y1"]))
        if y1 - y0 > 4:
            mods.append({"role": {"B": "base", "T": "top"}.get(b["role"], "typical"), "y0": y0, "y1": y1,
                         "v5_role": b["role"], "v5_partial": b["partial"], "v5_module": b["module"]})
    mods.sort(key=lambda m: -m["y1"])
    # the roof addition boundary comes from the main face too (same heights all round the building)
    a_band = next((b for b in BM["bands_px"] if b["role"] == "A"), None)
    st["roof_y"] = max(1, to_s(a_band["y1"])) if a_band else None
    if not a_band and mods:
        mods[-1]["y0"] = max(0, mods[-1]["y0"])
    st["modules"] = mods
    st["force_bands"] = {"from": f"{photo}/{main}", "roles": [m["v5_role"] for m in mods],
                         "partial": [m["v5_partial"] for m in mods], "states": {e["role"]: e["state"] for e in BM["stack"]}}
    jdump(st, os.path.join(DATA5, photo, sid, "stack.json"))
    return st["force_bands"]


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "detect"
    if cmd == "detect":
        have = [k for k in dict.fromkeys(CORNER_POS + CORNER_NEG + M5)
                if os.path.exists(os.path.join(DATA5, *k.split('/'), 'wide.json'))]
        for k in (sys.argv[2:] or have):
            try:
                r = detect(k)
                print(k, {s: (v.get("corner"), v.get("type"), v.get("fold_m"), v.get("cues")) for s, v in r["sides"].items()}, flush=True)
            except Exception as ex:
                import traceback; traceback.print_exc(); print("FAILED", k, ex)
        s, _ = evaluate(); print(s)
    elif cmd == "share":
        for k in sys.argv[2:]:
            print(k, share(k))
