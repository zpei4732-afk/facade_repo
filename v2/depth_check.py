"""
Cross-check the stack / elements / corners against the Depth Pro relief, and correct.

  python depth_check.py            -> writes depth_check.json (per building findings) + QA sheets
  python depth_check.py --apply    -> snaps stack cuts to depth edges (manual cuts: only when a clearly stronger
                                      depth edge is within 2.5 % of the height) and writes stack_overrides_depth.json

Signals (relief grid = rect / 2):
  * horizontal depth edges  E(y) = mean_x |d(relief)/dy|  -> slabs, ledges, balcony fronts, canopies
  * corner fold             two-segment fit of the column-mean relief along x
  * element sign            openings should be recessed, balconies / AC / awnings protrude
"""
import os, sys, json, math
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from common import *

APPLY = "--apply" in sys.argv
OVR_P = os.path.join(HERE, "stack_overrides.json")
OVR = json.load(open(OVR_P, encoding="utf-8"))


def nan_blur(a, s):
    v = np.isfinite(a)
    n = cv2.GaussianBlur(np.where(v, a, 0).astype(np.float32), (0, 0), s)
    d = cv2.GaussianBlur(v.astype(np.float32), (0, 0), s)
    return np.where(d > 1e-3, n / np.maximum(d, 1e-6), np.nan)


def edge_profile(rel, cpm):
    hp = rel - nan_blur(rel, 1.5 * cpm)                     # structures up to ~1.5 m
    sm = nan_blur(hp, 1.0)
    gy = np.abs(np.diff(sm, axis=0, prepend=np.nan))
    w = gy.shape[1]
    core = gy[:, int(0.1 * w):int(0.9 * w)]
    prof = np.nanmean(np.where(np.isfinite(core), core, np.nan), axis=1)
    prof = np.nan_to_num(prof)
    return cv2.GaussianBlur(prof.reshape(-1, 1).astype(np.float32), (1, 5), 1.5).ravel(), hp


def peaks(p, min_rel=1.5):
    thr = p.mean() + min_rel * p.std()
    return [i for i in range(1, len(p) - 1) if p[i] >= p[i - 1] and p[i] >= p[i + 1] and p[i] > thr]


def corner_fold(rel):
    col = np.nanmedian(rel, axis=0)
    x = np.arange(len(col)); ok = np.isfinite(col)
    if ok.sum() < 20:
        return None
    x, y = x[ok], col[ok]
    r1 = np.polyfit(x, y, 1); res1 = np.sum((np.polyval(r1, x) - y) ** 2)
    best = None
    for b in range(int(0.15 * len(x)), int(0.85 * len(x)), max(1, len(x) // 60)):
        a1 = np.polyfit(x[:b], y[:b], 1); a2 = np.polyfit(x[b:], y[b:], 1)
        res = np.sum((np.polyval(a1, x[:b]) - y[:b]) ** 2) + np.sum((np.polyval(a2, x[b:]) - y[b:]) ** 2)
        if best is None or res < best[0]:
            best = (res, b, a1[0], a2[0])
    res2, b, s1, s2 = best
    return {"gain": round(float(1 - res2 / max(res1, 1e-9)), 3), "x_cell": int(x[b]), "slope_change": float(s2 - s1)}


def main():
    findings = {}
    new_ovr = dict(OVR)
    for photo, bid, d in building_dirs():
        need = ["stack.json", "depth.npz", "depth.json", "facade.json"]
        if not all(os.path.exists(os.path.join(d, f)) for f in need):
            continue
        st = json.load(open(os.path.join(d, "stack.json"), encoding="utf-8"))
        dj = json.load(open(os.path.join(d, "depth.json"), encoding="utf-8"))
        fac = json.load(open(os.path.join(d, "facade.json"), encoding="utf-8"))
        z = np.load(os.path.join(d, "depth.npz"))
        rel = z["relief"].astype(np.float32); step = int(z["step"])
        H = st["size"][1]
        cpm = max(2.0, fac["px_per_m"] / step)
        prof, hp = edge_profile(rel, cpm)
        pk = peaks(prof)
        key = f"{photo}/{bid}"
        f = {"cuts": [], "corner": None, "sign_issues": [], "method": st["method"]}
        # ---- cuts vs depth edges
        new_spans = None
        win = 0.025 * H / step
        snapped = []
        for c in st["cuts"]:
            cc = c / step
            near = [p for p in pk if abs(p - cc) <= win]
            if not near:
                f["cuts"].append({"cut": c, "depth_edge": None})
                snapped.append(c)
                continue
            p = max(near, key=lambda q: prof[q])
            strength_cut = float(prof[int(min(len(prof) - 1, max(0, round(cc))))])
            ratio = float(prof[p] / max(1e-6, strength_cut))
            nc = int(p * step)
            take = (st["method"] != "manual") or (ratio > 1.6 and abs(nc - c) > 0.008 * H)
            f["cuts"].append({"cut": c, "depth_edge": nc, "delta_px": nc - c, "edge_ratio": round(ratio, 2), "snapped": bool(take)})
            snapped.append(nc if take else c)
        if APPLY and any(x.get("snapped") and x["delta_px"] != 0 for x in f["cuts"]):
            if key in OVR and "spans" in OVR[key]:
                spans = [list(s) for s in OVR[key]["spans"]]
                for x in f["cuts"]:
                    if x.get("snapped"):
                        for s in spans:
                            if s[0] == x["cut"]: s[0] = x["depth_edge"]
                            if s[1] == x["cut"]: s[1] = x["depth_edge"]
                new_ovr[key] = {**OVR[key], "spans": spans, "depth_snapped": True}
        # ---- corner fold
        cf = corner_fold(hp + nan_blur(rel, 1.5 * cpm))
        if cf and cf["gain"] > 0.6 and abs(cf["slope_change"]) * cpm > 0.35:
            cf["x_rect_px"] = cf["x_cell"] * step
            f["corner"] = cf
        # ---- element sign check
        for m in fac["stack"]:
            for e in m["elements"]:
                if e.get("depth_src") != "DepthPro":
                    continue
                k = ELEM.get(e["cls"], {}).get("kind")
                if k == "opening" and e["depth"] > 0.1:
                    f["sign_issues"].append({"module": m["role"], "cls": e["cls"], "measured": e["depth"], "expect": "recessed"})
                if e["cls"] in ("balcony_wall", "ac", "awning", "canopy", "planter", "fin", "ledge") and e["depth"] < -0.1:
                    f["sign_issues"].append({"module": m["role"], "cls": e["cls"], "measured": e["depth"], "expect": "protruding"})
        findings[key] = f
        qa(d, rel, prof, pk, st, snapped, step, f)
    jdump(findings, os.path.join(HERE, "depth_check.json"))
    if APPLY:
        jdump(new_ovr, os.path.join(HERE, "stack_overrides_depth.json"))
    n_cut = sum(1 for f in findings.values() for c in f["cuts"] if c.get("snapped") and c["delta_px"])
    n_cor = sum(1 for f in findings.values() if f["corner"])
    n_sig = sum(len(f["sign_issues"]) for f in findings.values())
    print(len(findings), "facades | cuts moved to depth edges:", n_cut, "| possible corners:", n_cor, "| sign issues:", n_sig)


def qa(d, rel, prof, pk, st, snapped, step, f):
    img = Image.open(os.path.join(d, "relief.jpg")).convert("RGB")
    W, Hh = img.size
    dr = ImageDraw.Draw(img)
    for p in pk:
        dr.line([(W - 30, p), (W, p)], fill=(255, 255, 255), width=2)
    for c in st["cuts"]:
        dr.line([(0, c / step), (W * 0.5, c / step)], fill=(255, 255, 0), width=2)
    for c in snapped:
        dr.line([(W * 0.5, c / step), (W, c / step)], fill=(0, 255, 255), width=2)
    if f["corner"]:
        x = f["corner"]["x_cell"]
        dr.line([(x, 0), (x, Hh)], fill=(255, 0, 255), width=3)
    # edge profile strip
    pw = 80
    strip = Image.new("RGB", (pw, Hh), (20, 20, 20))
    sd = ImageDraw.Draw(strip)
    mx = max(1e-6, prof.max())
    for y in range(len(prof)):
        sd.line([(0, y), (int(pw * prof[y] / mx), y)], fill=(200, 200, 200))
    out = Image.new("RGB", (W + pw, Hh)); out.paste(img, (0, 0)); out.paste(strip, (W, 0))
    out.save(os.path.join(d, "depth_check.jpg"), quality=85)


if __name__ == "__main__":
    main()
