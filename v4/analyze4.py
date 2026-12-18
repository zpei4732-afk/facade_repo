"""
v4 per-building analysis (doc "立面模組化 v4 改善文件" sections 2-5).

  python analyze4.py                 -> milestone-1 buildings (common4.M1)
  python analyze4.py all             -> every building with v2 outputs
  python analyze4.py IMG_0944/B1 ... -> listed buildings

Per building writes v4/out/<photo>/<id>/:
  building.json   visibility states, roles by evidence, bays, (M1[+M2..])xn group, module geometry (S/I/F, D levels),
                  material scheme, evidence (horizon, scale)
  elevation.svg   grid-snapped vector, layers S / I / F / sign, D-level greys, measured = solid, default = dashed
  side.svg        D-level step section + Depth Pro envelope (red)
  qa.jpg          rect + horizon + roles/states + consensus openings
Floor lines still come from the v2 manual/auto cuts (stack.json); roles do not.
"""
import os, sys, glob, math
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from common4 import *

import sys as _s; _s.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import repo_config as cfg  # noqa: E402
FONT = ImageFont.truetype(cfg.FONT, 28) if cfg.FONT else None


# ------------------------------------------------------------------ evidence
def above_evidence(photo_img, s, Hinv, W, H, wall_lab):
    """Strip just above the facade top (in the original photo): sky or a clear change = roof line seen.
    Returns (state, sky_frac, dE) state in {'seen', 'truncated'}"""
    ys = np.linspace(-0.06 * H, -0.01 * H, 8)
    xs = np.linspace(0.08 * W, 0.92 * W, 24)
    pts = np.array([[x, y] for y in ys for x in xs])
    f = to_full(Hinv, pts) * s
    h, w = photo_img.shape[:2]
    ok = (f[:, 0] >= 0) & (f[:, 1] >= 0) & (f[:, 0] < w - 1) & (f[:, 1] < h - 1)
    if ok.mean() < 0.5:
        return "truncated", 0.0, 0.0
    px = photo_img[f[ok, 1].astype(int), f[ok, 0].astype(int)]
    hsv = cv2.cvtColor(px.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(float)
    sky = (hsv[:, 2] > 150) & ((hsv[:, 1] < 50) | ((hsv[:, 0] > 90) & (hsv[:, 0] < 130)))
    lab = rgb_to_lab(px)
    dE = float(np.linalg.norm(np.median(lab, 0) - wall_lab)) if wall_lab is not None else 0.0
    return "seen", float(sky.mean()), dE


def border_truncation(Hinv, W, H, full_wh):
    Wf, Hf = full_wh
    c = to_full(Hinv, np.array([[0, 0], [W, 0], [W, H], [0, H]], float))
    tol_x, tol_y = 0.012 * Wf, 0.012 * Hf
    return {"top": bool(min(c[0, 1], c[1, 1]) < tol_y), "bottom": bool(max(c[2, 1], c[3, 1]) > Hf - tol_y),
            "left": bool(min(c[0, 0], c[3, 0]) < tol_x), "right": bool(max(c[1, 0], c[2, 0]) > Wf - tol_x)}


# ------------------------------------------------------------------ masks
def class_masks(insts, W, H):
    M = {}
    for ins in insts:
        c = ins["cls"]
        m = paste(ins, W, H)
        if c == "grille":   # a grille hangs in front of an opening: its box is opening evidence
            x, y, w, h = ins["box"]
            M.setdefault("grille_box", np.zeros((H, W), bool))[y:y + h, x:x + w] = True
        M.setdefault(c, np.zeros((H, W), bool))
        M[c] |= m
    return M


def union(M, names, H, W):
    u = np.zeros((H, W), bool)
    for n in names:
        if n in M:
            u |= M[n]
    return u


def seg_layout(M, y0, y1, W, Wn=96):
    H = M["_H"]
    occ = union(M, OPENING_CLS | {"grille_box", "balcony_wall", "railing"}, H, W)[y0:y1].astype(np.float32)
    hid = union(M, OCCL, H, W)[y0:y1].astype(np.float32)
    hn = max(4, int(round(Wn * (y1 - y0) / W)))
    o = cv2.GaussianBlur(cv2.resize(occ, (Wn, hn), interpolation=cv2.INTER_AREA), (0, 0), 1.2)
    o[cv2.resize(hid, (Wn, hn), interpolation=cv2.INTER_AREA) > 0.3] = np.nan   # trees / vehicles: unknown, not empty
    return o


def layout_sim(a, b):
    """bottom-aligned comparison (floor line = bottom); partial segments compare their visible rows"""
    h = min(len(a), len(b))
    if h < 4:
        return 0.0
    A, B = a[-h:], b[-h:]
    best = 0.0
    for dy in (-2, -1, 0, 1, 2):          # floor cuts are +-2 % off: small shift search
        for dx in (-2, -1, 0, 1, 2):
            Bs = np.roll(np.roll(B, dy, 0), dx, 1)
            v = np.isfinite(A) & np.isfinite(Bs)
            if v.mean() < 0.3:
                continue
            best = max(best, soft_iou(A[v], Bs[v]))
    return best


# ------------------------------------------------------------------ roles by evidence
def assign_roles(segs, lay, ppm, y_h, trunc, above, has_roof_add, M, W):
    """segs bottom->top [(y0,y1)]; returns roles, states, notes"""
    n = len(segs)
    hs = np.array([b - a for a, b in segs], float)
    fh = float(np.median(hs[1:-1])) if n >= 3 else float(np.median(hs))
    roles = ["M"] * n
    partial = [bool(h < 0.8 * fh) for h in hs]
    # states follow the labeller's definitions: present = clearly seen; unobserved = unclear / only partly seen;
    # absent = not visible at all (every building HAS a B and a roof edge, so absent never means "does not exist").
    # A_exists keeps the existence fact apart for the statistics (None = cannot tell).
    st = {"B": "unobserved", "T": "unobserved", "A": "present" if has_roof_add else "absent",
          "A_exists": True if has_roof_add else (None if trunc["top"] else False)}
    notes = []
    H = M["_H"]
    # ---- B: the camera horizon (CAM_H above ground) tells which visible band is street level
    y0, y1 = segs[0]
    shop = union(M, {"storefront", "shutter", "door"}, H, W)[y0:y1].mean() > 0.04
    if y_h is not None:
        # scale-free test (tuned on the labelled TUNE set): the lowest band is (the top of) the ground floor when
        # its top edge lies no more than 2 floor heights above the estimated ground (horizon + camera height)
        ground = y_h + CAM_H * ppm
        r = (ground - y0) / fh
        if y_h < y0:
            st["B"] = "unobserved"
            street = union(M, {"storefront", "shutter", "door", "sign", "letters", "awning"}, H, W)[y0:y1].mean()
            if street >= 0.4:
                roles[0] = "B"      # street level by its shopfront / signs, but its design is covered: no geometry
                notes.append(f"horizon above the lowest band (camera raised); shopfront/sign cover {street:.2f} -> street level, B unobserved (covered)")
            else:
                notes.append(f"horizon above the lowest band (camera raised) -> cannot tell street level, B unobserved")
        elif r <= 2.0:
            roles[0] = "B"; st["B"] = "present"
            notes.append(f"lowest band top {r:.2f} floor heights above ground -> street level"
                         + (" (horizon below the photo: upper part of a tall ground floor)" if y_h > y1 else ""))
        else:
            st["B"] = "absent"
            notes.append(f"lowest band top {r:.2f} floor heights above ground -> about floor {int(r) + 1}, B not in view (absent)")
    elif shop:
        roles[0] = "B"; st["B"] = "present"; notes.append("no horizon; storefront/shutter evidence -> B")
    if st["B"] == "present" and trunc["bottom"]:
        notes.append("B cut by the photo bottom (partial)")
    # ---- M reference = complete non-B bands
    mids = [i for i in range(n) if roles[i] != "B" and not partial[i]]
    ref = mids[:-1] if len(mids) > 2 else mids
    def sim_to_m(i):
        s = [layout_sim(lay[i], lay[j]) for j in ref if j != i]
        return max(s) if s else 0.0
    # ---- T: top band, roof line must be seen (or a roof addition sits on it)
    top = n - 1
    if top > 0 or roles[top] != "B":
        seen = above[0] == "seen" and (above[1] > 0.3 or above[2] > 12)
        short = partial[top] or hs[top] < 0.6 * FLOOR_PRIOR * ppm
        has_ref = any(j != top for j in ref)
        sm = sim_to_m(top) if has_ref else 1.0   # nothing to compare with: a full-height band is a floor
        if roles[top] != "B":
            if (seen or has_roof_add) and (short or sm < 0.45):
                roles[top] = "T"; st["T"] = "present"
                notes.append(f"top band {'short' if short else 'differs from M'} (sim {sm:.2f}) and roof line seen -> T")
            elif (seen or has_roof_add) and sm >= 0.45:
                # labelled convention: every building has a roof edge -> seen roof line = T present; the top band
                # itself is a full floor, so T geometry falls back to a default parapet strip
                st["T"] = "present"; st["T_default"] = True
                notes.append(f"top band repeats M (sim {sm:.2f}); roof line seen -> T present (default parapet geometry)")
            else:
                st["T"] = "absent" if trunc["top"] else "unobserved"
                notes.append(f"roof line not seen (truncated={trunc['top']}) -> T unobserved, top band kept as M{' (partial)' if short else ''}")
    return roles, st, partial, fh, notes


def m_groups(lay, idx, thr=0.45):
    """label complete M floors by layout similarity; find the shortest repeating group (M1[+M2..])"""
    parent = list(range(len(idx)))          # single-link clustering of floors

    def root(a):
        while parent[a] != a:
            a = parent[a]
        return a
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            if layout_sim(lay[idx[a]], lay[idx[b]]) >= thr:
                parent[root(b)] = root(a)
    rs = {}
    labels = [rs.setdefault(root(a), len(rs)) for a in range(len(idx))]
    period = None
    for k in range(1, min(4, len(labels)) + 1):
        if all(labels[i] == labels[i + k] for i in range(len(labels) - k)):
            period = k
            break
    if period is None or (period > 1 and len(labels) < 2 * period):
        period = len(labels)   # no proven repetition: the whole band list is one group, n = 1
    return labels, period


def bays_from(M, rows, W, ppm):
    H = M["_H"]
    occ = union(M, OPENING_CLS | {"grille_box"}, H, W)
    prof = np.zeros(W)
    for y0, y1 in rows:
        prof += occ[y0:y1].mean(0)
    prof = prof - prof.mean()
    if np.abs(prof).sum() < 1e-6:
        return 1, 0.0
    ac = np.correlate(prof, prof, "full")[W - 1:]
    ac /= ac[0] + 1e-9
    ac = ac * W / np.maximum(1, W - np.arange(W))      # unbiased: only W-lag samples overlap at a lag
    best = (1, 0.0)
    for nb in range(2, 7):
        lag = W / nb
        if lag / ppm < 1.2:
            break
        v = float(np.interp(lag, np.arange(W), ac))
        if v > 0.45 and v > best[1] + 0.05:
            best = (nb, v)
    return best


DETREND_LOG = []


def detrend(relief, step, M, bands, W, H):
    """Depth Pro relief keeps metre-scale offsets per band (seen as whole floors 'protruding' 0.5 m).
    Per band: robust plane a + b.x + c.y fitted on WALL pixels only (no SAM element, no occluder), subtracted."""
    rel = relief.copy()
    el = union(M, set(ELEM) | {"grille_box"} | OCCL, H, W)
    el = cv2.dilate(el.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    elq = el[::step, ::step][:rel.shape[0], :rel.shape[1]]
    yy, xx = np.mgrid[0:rel.shape[0], 0:rel.shape[1]].astype(np.float32)
    if os.environ.get("FACADE_V5") == "1":
        # v5 (note section 2.1): ONE wall surface for the whole building (plane + gentle vertical bend of the
        # monocular depth), then per band only a CONSTANT offset (a median cannot swallow a balcony or a recess the
        # way a free per-band plane did). Wall = everything except openings, fixtures, occluders and sky: SAM's
        # relief classes fire on plain brick (0773: 75 % 'element') and would starve the upper floors of samples.
        el = union(M, OPENING_CLS | F_CLS | OCCL | {"grille_box", "sky", "roof_add"}, H, W)
        el = cv2.dilate(el.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        elq = el[::step, ::step][:rel.shape[0], :rel.shape[1]]
        rows = np.zeros(rel.shape[0], bool)
        for y0, y1 in bands:
            rows[y0 // step:max(y0 // step + 1, y1 // step)] = True
        # background seen past the parapet / beside the building (tens of metres away) must not drive the fit
        wm = ~elq & np.isfinite(rel) & rows[:, None] & (np.abs(np.nan_to_num(rel, nan=99)) < 2.0)
        if wm.sum() > 300:
            yn = yy / max(1, rel.shape[0]); xn = xx / max(1, rel.shape[1])
            X = np.c_[np.ones(wm.sum()), xn[wm], yn[wm], yn[wm] ** 2]
            z = rel[wm]; w = np.ones(len(z))
            for _ in range(8):
                coef = np.linalg.lstsq(X * w[:, None], z * w, rcond=None)[0]
                r = z - X @ coef
                s = 1.4826 * np.median(np.abs(r)) + 1e-4
                w = np.clip(1.5 * s / np.maximum(np.abs(r), 1e-6), 0, 1)
            rel = rel - (coef[0] + coef[1] * xn + coef[2] * yn + coef[3] * yn ** 2)
            DETREND_LOG.clear()
            for y0, y1 in bands:
                a, b = y0 // step, max(y0 // step + 1, y1 // step)
                blk = rel[a:b]
                sel = ~elq[a:b] & np.isfinite(blk) & (np.abs(np.nan_to_num(blk, nan=99)) < 4.0)
                v = blk[sel]
                if len(v) > 50:
                    # constant + horizontal slope per floor (oblique shots tilt each floor differently); a slope
                    # along x cannot absorb a balcony slab or a ledge, which are horizontal
                    xs_ = xx[a:b][sel] / max(1, rel.shape[1])
                    X = np.c_[np.ones(len(v)), xs_]
                    w = np.ones(len(v))
                    for _ in range(6):
                        cf = np.linalg.lstsq(X * w[:, None], v * w, rcond=None)[0]
                        rr = v - X @ cf
                        s = 1.4826 * np.median(np.abs(rr)) + 1e-4
                        w = np.clip(1.5 * s / np.maximum(np.abs(rr), 1e-6), 0, 1)
                    rel[a:b] -= cf[0] + cf[1] * xx[a:b] / max(1, rel.shape[1])
                    DETREND_LOG.append({"y0": int(y0), "y1": int(y1), "offset_m": round(float(cf[0] + cf[1] / 2), 3),
                                        "x_slope_m": round(float(cf[1]), 3)})
            return rel
    for y0, y1 in bands:
        a, b = y0 // step, max(y0 // step + 1, y1 // step)
        band = rel[a:b]
        wm = ~elq[a:b] & np.isfinite(band)
        if wm.sum() < 200:
            v = band[np.isfinite(band)]
            if len(v):
                rel[a:b] -= np.median(v)
            continue
        X = np.c_[np.ones(wm.sum()), xx[a:b][wm] / 100, yy[a:b][wm] / 100]
        z = band[wm]
        w = np.ones(len(z))
        for _ in range(6):
            coef = np.linalg.lstsq(X * w[:, None], z * w, rcond=None)[0]
            r = z - X @ coef
            s = 1.4826 * np.median(np.abs(r)) + 1e-4
            w = np.clip(1.5 * s / np.maximum(np.abs(r), 1e-6), 0, 1)   # Huber
        rel[a:b] -= coef[0] + coef[1] * xx[a:b] / 100 + coef[2] * yy[a:b] / 100
    return rel


def shift(a, dx, dy, fill):
    """translate a 2-D array by (dx, dy) with padding (no wrap-around)"""
    out = np.full_like(a, fill)
    h, w = a.shape
    xs, xd = (0, dx) if dx >= 0 else (-dx, 0)
    ys, yd = (0, dy) if dy >= 0 else (-dy, 0)
    out[yd:h - ys if ys else h, xd:w - xs if xs else w] = a[ys:h - yd if yd else h, xs:w - xd if xd else w]
    return out


# ------------------------------------------------------------------ consensus geometry of one module type
def module_geometry(img, M, relief, step, samples, W, ppm, bays, sigma, role):
    """samples: [(y0,y1)] of the same type. Returns module dict in metres (origin bottom-left, y up)."""
    H = M["_H"]
    hpx = int(round(np.median([b - a for a, b in samples])))
    uw = W // bays
    n = len(samples) * bays

    occl = union(M, OCCL, H, W)
    opening_ev = union(M, OPENING_CLS | {"grille_box"}, H, W) & ~occl

    def crops(arr, fill):
        out = []
        for y0, y1 in samples:
            m = cv2.resize(arr[y0:y1].astype(np.float32), (W, hpx), interpolation=cv2.INTER_AREA)
            for b in range(bays):
                out.append(m[:, b * uw:(b + 1) * uw])
        return out

    # align samples (bays are not exactly W/bays, floor cuts are a few cm off): shift to the reference sample
    ev = crops(opening_ev, 0)
    ref = int(np.argmax([e.sum() for e in ev]))
    q = 4   # search at 1/4 resolution
    evq = [cv2.resize(e, (max(4, e.shape[1] // q), max(4, e.shape[0] // q)), interpolation=cv2.INTER_AREA) for e in ev]
    mx_, my_ = int((0.2 * uw if bays > 1 else 0.04 * uw) / q), int(0.06 * hpx / q)
    shifts = []
    for e in evq:
        best, bs = -1, (0, 0)
        for dy in range(-my_, my_ + 1):
            for dx in range(-mx_, mx_ + 1):
                v = float((evq[ref] * shift(e, dx, dy, 0)).sum())
                if v > best:
                    best, bs = v, (dx * q, dy * q)
        shifts.append(bs)

    # where each bay really starts (consensus coordinates are in the reference sample's frame)
    bay_dx = [float(np.mean([shifts[s * bays + b][0] for s in range(len(samples))])) for b in range(bays)]
    # content at crop x' of bay b shows at consensus u = x' + dx_b  ->  absolute X = b*uw + u - dx_b
    bay_x0 = [b * uw - bay_dx[b] for b in range(bays)]

    def stack(mask):
        return np.mean([shift(c, dx, dy, 0) for c, (dx, dy) in zip(crops(mask, 0), shifts)], 0)

    def stack_relief():
        out = []
        for y0, y1 in samples:
            r = relief[y0 // step:max(y0 // step + 2, y1 // step)].astype(np.float32)
            r = cv2.resize(r, (W, hpx), interpolation=cv2.INTER_LINEAR)
            for b in range(bays):
                out.append(r[:, b * uw:(b + 1) * uw])
        return np.nanmedian(np.stack([shift(c, dx, dy, np.nan) for c, (dx, dy) in zip(out, shifts)]), 0)
    vote = stack(opening_ev)
    rel = stack_relief()
    sig_n = sigma / math.sqrt(max(1, n))
    thr = max(0.06, 2.5 * sig_n)
    k = max(3, int(0.12 * ppm)) | 1
    om = cv2.morphologyEx((vote >= 0.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    om = cv2.morphologyEx(om, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(om, 8)
    to_m = lambda v: round(float(v) / ppm, 3)
    openings = []
    cls_votes = {c: stack(M[c] & ~occl) for c in OPENING_CLS if c in M}
    grille_v = stack(M["grille"]) if "grille" in M else None
    for i in range(1, nlab):
        x, y, w, h, a = stats[i]
        if w / ppm < 0.25 or h / ppm < 0.25:
            continue
        comp = lab[y:y + h, x:x + w] == i
        # a grille box alone is not an opening (balcony railings read as grilles): need window/door/shop support
        if cls_votes:
            sup = max(float((cls_votes[c][y:y + h, x:x + w] * comp).sum() / max(1, comp.sum())) for c in cls_votes)
            if sup < OPEN_SUPPORT:
                continue
        shape, r = fit_shape(comp, "window", ppm)
        inf = max(cls_votes, key=lambda c: (cls_votes[c][y:y + h, x:x + w] * comp).mean()) if cls_votes else "window"
        if shape == "rect" and "arch" in cls_votes and h > 0.9 * w:
            # soft arch test on the vote map itself: SAM says arch on many samples and the top corners are emptier
            av = float((cls_votes["arch"][y:y + h, x:x + w] * comp).sum() / max(1, comp.sum()))
            c = max(2, int(0.22 * w))
            vv = vote[y:y + h, x:x + w]
            top = (vv[:c, :c].mean() + vv[:c, -c:].mean()) / 2
            bot = (vv[-c:, :c].mean() + vv[-c:, -c:].mean()) / 2
            if av > 0.25 and top < 0.6 * bot:
                shape, r = "arch", w / 2
        if shape == "arch":
            inf = "arch"
        elif inf == "arch":
            inf = "window"          # SAM 'arched window' on a mask that is not arched
        if role == "B" and h / ppm > 1.8 and inf == "window":
            inf = "storefront"
        if inf == "slot" and (h / ppm > 0.45 or w / ppm > 2.0):
            continue                # SAM 'ventilation slot' on a balcony railing: a fixture, not a hole in the wall
        if inf == "shutter" and h / ppm < 1.2:
            continue                # a rolled-up shutter box or an awning band, not a shutter-closed opening
        er = cv2.erode(comp.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        dv = rel[y:y + h, x:x + w][er] if er.sum() > 20 else rel[y:y + h, x:x + w][comp]
        dv = dv[np.isfinite(dv)]
        dmed = float(np.median(dv)) if len(dv) else 0.0
        meas = bool(len(dv) and dmed < -thr)
        depth = round(dmed, 3) if meas else ELEM.get(inf, {"depth": -0.12})["depth"]
        g = float((grille_v[y:y + h, x:x + w] * comp).mean() / max(1e-6, comp.mean())) if grille_v is not None else 0.0
        openings.append({"x": to_m(x), "y": to_m(hpx - (y + h)), "w": to_m(w), "h": to_m(h), "shape": shape,
                         "r": to_m(r) if shape != "rect" else 0.0, "infill": INFILL_OF.get(inf, "I_window"),
                         "depth": depth, "D": d_level(depth), "measured": meas,
                         "support": round(float((vote[y:y + h, x:x + w] * comp).sum() / max(1, comp.sum())), 2),
                         "grille": round(g, 2) >= 0.5, "grille_p": round(g, 2)})
    opening_px = (om > 0)

    # ---- S relief: SAM relief classes (outline) + Depth Pro (depth); depth-only structures added
    relief_rects = []
    # fixtures (signs, awnings, AC, railings, grilles) and occluders are not shell: keep them out of S depth
    fx = stack(union(M, F_CLS | OCCL | {"grille_box"}, H, W)) >= 0.3
    used = opening_px.copy() | fx
    for c in sorted(S_RELIEF):
        if c not in M:
            continue
        v = stack(M[c] & ~occl)
        m = cv2.morphologyEx((v >= 0.5).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        nl, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, nl):
            x, y, w, h, a = st[i]
            if min(w, h) / ppm < 0.10 or (w * h) / ppm ** 2 < 0.04:
                continue
            comp = lb == i
            wm, hm = w / ppm, h / ppm
            # plausibility (SAM's structural prompts fire on plain wall): shape rules per class
            if a > 0.35 * uw * hpx and c not in ("ledge",):
                continue
            if c in ("pilaster", "column", "fin") and not (hm >= 2 * wm and wm < 0.8):
                continue
            if c in ("ledge",) and not (wm >= 3 * hm and hm < 0.45):
                continue
            if c == "canopy" and not (hm < 0.5 and wm > 0.4):
                continue
            ov = (comp & opening_px).sum() / max(1, comp.sum())
            if c == "frame":
                # a surround belongs to its opening (drawn as the opening's frame), not a separate block
                for o in openings:
                    ox, oy = o["x"] * ppm, hpx - (o["y"] + o["h"]) * ppm
                    if x < ox + o["w"] * ppm + 0.1 * ppm and x + w > ox - 0.1 * ppm and y < oy + o["h"] * ppm + 0.1 * ppm and y + h > oy - 0.1 * ppm:
                        o["surround"] = True
                continue
            if ov > 0.5:
                continue
            ring = cv2.dilate(comp.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~comp & ~opening_px & ~fx
            inner = rel[comp & ~fx]; outer = rel[ring]
            inner, outer = inner[np.isfinite(inner)], outer[np.isfinite(outer)]
            off = float(np.median(inner) - (np.median(outer) if len(outer) > 10 else 0.0)) if len(inner) > 10 else 0.0
            prior = ELEM[c]["depth"]
            meas = abs(off) > thr and np.sign(off) == np.sign(prior)
            # deep classes (balcony walls, canopies, planters, fins) must be confirmed by depth
            if abs(prior) >= 0.2 and not meas:
                continue
            dep = round(off, 3) if meas else prior
            if d_level(dep) == "D0":
                continue            # flush with the wall: nothing to model
            relief_rects.append({"cls": c, "x": to_m(x), "y": to_m(hpx - (y + h)), "w": to_m(w), "h": to_m(h),
                                 "depth": dep, "D": d_level(dep), "measured": bool(meas), "src": "SAM+depth" if meas else "SAM",
                                 "support": round(float(v[comp].mean()), 2)})
            used |= comp
    # depth-only structure (ledges, slabs, fins, recesses) the SAM pass missed
    rr = cv2.medianBlur(np.nan_to_num(rel, nan=0.0).astype(np.float32), 5)
    for sgn in (1, -1):
        m = ((sgn * rr) > max(thr, 0.08)) & ~used
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        nl, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, nl):
            x, y, w, h, a = st[i]
            if min(w, h) / ppm < 0.10 or a / ppm ** 2 < 0.06 or a < 0.5 * w * h:
                continue
            off = float(np.median(rr[lb == i]))
            if abs(off) > 2.5:
                continue            # beyond any facade relief: background seen through / depth failure
            cls =("slab" if w / h >= 3 else "fin" if h / w >= 3 else "panel") if sgn > 0 else "recess"
            relief_rects.append({"cls": cls, "x": to_m(x), "y": to_m(hpx - (y + h)), "w": to_m(w), "h": to_m(h),
                                 "depth": round(off, 3), "D": d_level(off), "measured": True, "src": "depth", "support": 1.0})

    # ---- F fixtures: probability per unit + positions (for re-generation)
    fixtures = []
    for c in sorted(F_CLS - {"grille"}):
        if c not in M:
            continue
        v = stack(M[c] & ~occl)
        m = (v >= 0.34).astype(np.uint8)
        nl, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, nl):
            x, y, w, h, a = st[i]
            if min(w, h) / ppm < 0.12:
                continue
            fixtures.append({"type": "F_" + c, "x": to_m(x), "y": to_m(hpx - (y + h)), "w": to_m(w), "h": to_m(h),
                             "p": round(float(v[lb == i].mean()), 2), "depth": ELEM[c]["depth"]})
    for j, o in enumerate(openings):
        if o["grille"]:
            fixtures.append({"type": "F_grille", "slot": f"opening_{j}", "p": o["grille_p"], "depth": ELEM["grille"]["depth"]})

    # ---- grid snapping (8 cm), details < 10 cm dropped, support < 0.5 dropped
    uw_m, h_m = to_m(uw), to_m(hpx)
    xs = [0.0, uw_m] + [e[k] for e in openings + relief_rects for k in ("x",)] + [e["x"] + e["w"] for e in openings + relief_rects]
    ysv = [0.0, h_m] + [e["y"] for e in openings + relief_rects] + [e["y"] + e["h"] for e in openings + relief_rects]
    mx, gx = snap_values(xs, 0.08)
    my, gy = snap_values(ysv, 0.08)
    def snap(e):
        a, b = mx[round(e["x"], 3)], mx[round(e["x"] + e["w"], 3)]
        c, d = my[round(e["y"], 3)], my[round(e["y"] + e["h"], 3)]
        e["x"], e["w"], e["y"], e["h"] = a, round(b - a, 3), c, round(d - c, 3)
        return e
    openings = [snap(e) for e in openings if e["support"] >= 0.5]
    relief_rects = [snap(e) for e in relief_rects if e["support"] >= 0.5]
    openings = [e for e in openings if e["w"] >= 0.10 and e["h"] >= 0.10]
    relief_rects = [e for e in relief_rects if e["w"] >= 0.10 and e["h"] >= 0.10]
    def biou(a, b):
        ix = max(0, min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"]))
        iy = max(0, min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"]))
        i = ix * iy
        return i / max(1e-9, a["w"] * a["h"] + b["w"] * b["h"] - i)
    keep = []
    for e in sorted(relief_rects, key=lambda e: (not e["measured"], -e["support"])):
        if all(biou(e, k) < 0.6 for k in keep):
            keep.append(e)
    relief_rects = keep
    gx = sorted(set(mx.values())); gy = sorted(set(my.values()))
    return {"unit_w": uw_m, "w": round(W / ppm, 3), "h": h_m, "bays": bays, "samples": len(samples),
            "bay_x0": [to_m(v) for v in bay_x0],
            "depth_noise_m": round(sig_n, 3), "depth_thr_m": round(thr, 3),
            "grid": {"x": gx, "y": gy}, "openings": openings, "relief": relief_rects, "fixtures": fixtures,
            "_rel": rel, "_vote": vote}


# ------------------------------------------------------------------ materials
def scheme_from(d2):
    p = os.path.join(d2, "materials.json")
    if not os.path.exists(p):
        return {}
    J = jload(p)
    sch = {}
    for m in J.get("modules", []):
        mats = sorted(m.get("materials", []), key=lambda x: -x["share"])
        if mats:
            sch.setdefault("wall_" + m["role"], mats[0]["mean"]["hex"])
            if len(mats) > 1 and mats[1]["share"] > 0.15:
                sch.setdefault("wall2_" + m["role"], mats[1]["mean"]["hex"])
    el = {}
    for e in J.get("elements", []):
        if e.get("main"):
            el.setdefault(e["cls"], []).append(rgb_to_lab([[int(e["main"][0]["hex"][i:i + 2], 16) for i in (1, 3, 5)]])[0])
    for c, slot in (("glass", "glass"), ("frame_alu", "frame"), ("grille", "metal"), ("shutter", "shutter"), ("awning", "awning")):
        if c in el:
            sch[slot] = hexc(lab_to_rgb(np.median(el[c], 0))[0])
    return sch


# ------------------------------------------------------------------ drawing
D_GREY = {"D-1": "#5a5a5a", "D0": "#ffffff", "D+1": "#d9d9d9", "D+2": "#bdbdbd", "D+3": "#9e9e9e"}
D_STROKE = {"D-1": 0.6, "D0": 0.8, "D+1": 1.2, "D+2": 1.6, "D+3": 2.0}


def svg_module(o, mod, x0, y0, s, unit_only=False):
    """o: list of svg strings per layer dict; module drawn with bottom-left at (x0, y0) in svg px (y down)"""
    H = mod["h"]
    reps = [0] if unit_only else range(mod["bays"])
    for b in reps:
        bx = x0 + b * mod["unit_w"] * s
        for gxv in mod["grid"]["x"]:
            o["grid"].append(f'<line x1="{bx + gxv * s:.1f}" y1="{y0 - H * s:.1f}" x2="{bx + gxv * s:.1f}" y2="{y0:.1f}"/>')
        for gyv in mod["grid"]["y"]:
            o["grid"].append(f'<line x1="{bx:.1f}" y1="{y0 - gyv * s:.1f}" x2="{bx + mod["unit_w"] * s:.1f}" y2="{y0 - gyv * s:.1f}"/>')
        for e in sorted(mod["relief"], key=lambda e: e["depth"]):
            X, Y, Wd, Hd = bx + e["x"] * s, y0 - (e["y"] + e["h"]) * s, e["w"] * s, e["h"] * s
            dash = "" if e["measured"] else ' stroke-dasharray="4 3"'
            o["S"].append(f'<rect x="{X:.1f}" y="{Y:.1f}" width="{Wd:.1f}" height="{Hd:.1f}" fill="{D_GREY[e["D"]]}" '
                          f'stroke-width="{D_STROKE[e["D"]]}"{dash}><title>{e["cls"]} {e["depth"]:+.2f} m {e["D"]}</title></rect>')
        for j, e in enumerate(mod["openings"]):
            X, Y, Wd, Hd = bx + e["x"] * s, y0 - (e["y"] + e["h"]) * s, e["w"] * s, e["h"] * s
            dash = "" if e["measured"] else ' stroke-dasharray="4 3"'
            if e["shape"] == "arch":
                r = Wd / 2
                path = f'M{X:.1f},{Y + Hd:.1f} L{X:.1f},{Y + r:.1f} A{r:.1f},{r:.1f} 0 0 1 {X + Wd:.1f},{Y + r:.1f} L{X + Wd:.1f},{Y + Hd:.1f} Z'
            elif e["shape"] == "circle":
                path = f'M{X:.1f},{Y + Hd / 2:.1f} a{Wd / 2:.1f},{Hd / 2:.1f} 0 1 0 {Wd:.1f},0 a{Wd / 2:.1f},{Hd / 2:.1f} 0 1 0 {-Wd:.1f},0'
            else:
                path = f'M{X:.1f},{Y:.1f} h{Wd:.1f} v{Hd:.1f} h{-Wd:.1f} Z'
            if e.get("surround"):
                g = 0.08 * s
                o["S"].append(f'<rect x="{X - g:.1f}" y="{Y - g:.1f}" width="{Wd + 2 * g:.1f}" height="{Hd + 2 * g:.1f}" '
                              f'fill="{D_GREY["D+1"]}" stroke-width="{D_STROKE["D+1"]}" stroke-dasharray="4 3"><title>surround (default +0.08)</title></rect>')
            o["S"].append(f'<path d="{path}" fill="{D_GREY[e["D"]]}" stroke-width="{D_STROKE["D0"]}"{dash}><title>opening {j} {e["infill"]} {e["depth"]:+.2f} m</title></path>')
            # infill: frame inset + mullion for windows
            ins = 0.05 * s
            if e["infill"] in ("I_window", "I_window_arch", "I_storefront", "I_door"):
                o["I"].append(f'<rect x="{X + ins:.1f}" y="{Y + (Wd / 2 if e["shape"] == "arch" else ins):.1f}" width="{Wd - 2 * ins:.1f}" '
                              f'height="{max(1, Hd - 2 * ins - (Wd / 2 - ins if e["shape"] == "arch" else 0)):.1f}"/>')
                if e["w"] > 0.9 and e["infill"] != "I_door":
                    o["I"].append(f'<line x1="{X + Wd / 2:.1f}" y1="{Y + ins:.1f}" x2="{X + Wd / 2:.1f}" y2="{Y + Hd - ins:.1f}"/>')
            elif e["infill"] == "I_shutter":
                for t in np.arange(Y + 6, Y + Hd, 6):
                    o["I"].append(f'<line x1="{X:.1f}" y1="{t:.1f}" x2="{X + Wd:.1f}" y2="{t:.1f}"/>')
        # fixtures (grilles, AC, pipes, signs, awnings) are not the building body: recorded in JSON, not drawn


def write_svgs(dout, B, mods, ppm):
    s = 40.0  # px per metre
    stack = B["stack"]
    total_h = 1.0
    for e in stack:
        if e["state"] != "present":
            continue
        for nm in (e.get("group") or ([e["module"]] if e.get("module") else [])):
            total_h += mods[nm]["h"] * e.get("n_draw", e.get("n", 1))
    W = max(m["w"] for m in mods.values()) if mods else 5
    o = {k: [] for k in ("grid", "S", "I", "F", "sign", "label")}
    y = total_h * s + 20
    for e in stack:
        names = e.get("group") or ([e["module"]] if e.get("module") else [])
        reps = e.get("n_draw", e.get("n", 1))
        if e["state"] != "present" or not names:
            o["label"].append(f'<text x="{W * s + 30:.0f}" y="{y - 6:.0f}">{e["role"]}: {e["state"]}</text>')
            o["label"].append(f'<line x1="0" y1="{y:.0f}" x2="{W * s:.0f}" y2="{y:.0f}" stroke-dasharray="8 6"/>')
            continue
        for r in range(reps):
            for nm in names:
                mod = mods[nm]
                svg_module(o, mod, 10, y, s)
                o["label"].append(f'<text x="{W * s + 30:.0f}" y="{y - mod["h"] * s / 2:.0f}">{e["role"]} {nm}'
                                  f'{" ×" + str(reps) if reps > 1 and r == 0 else ""}</text>')
                y -= mod["h"] * s
    for sg in B.get("signs", []):
        pass
    Wpx, Hpx = W * s + 260, total_h * s + 40
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{Wpx:.0f}" height="{Hpx:.0f}" viewBox="0 0 {Wpx:.0f} {Hpx:.0f}" font-family="sans-serif" font-size="13">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g id="grid" stroke="#c8d8ff" stroke-width="0.5">' + "".join(o["grid"]) + "</g>",
           '<g id="S" stroke="#000" fill="none">' + "".join(o["S"]) + "</g>",
           '<g id="I" stroke="#2a6fbf" stroke-width="0.7" fill="none">' + "".join(o["I"]) + "</g>",
           '<g id="label" fill="#333" stroke="#999">' + "".join(o["label"]) + "</g>",
           f'<g font-size="11" fill="#555"><text x="10" y="{Hpx - 8:.0f}">實線 = Depth Pro 實測 · 虛線 = 類別預設 · 灰階 = 深度層級 (D-1 深 … D+3) · 黑 = 本體 S / 藍 = 填充 I · 招牌、鐵窗、冷氣、管線不畫</text></g>',
           "</svg>"]
    open(os.path.join(dout, "elevation.svg"), "w", encoding="utf-8").write("\n".join(svg))


def write_side(dout, B, mods, prof):
    s = 40.0
    rows = []
    y = 0.0
    segs = []
    for e in B["stack"]:
        names = e.get("group") or ([e["module"]] if e.get("module") else [])
        if e["state"] != "present" or not names:
            continue
        for r in range(e.get("n", 1)):
            for nm in names:
                segs.append((y, mods[nm])); y += mods[nm]["h"]
    Ht = y
    xs0 = 160
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="420" height="{Ht * s + 60:.0f}" font-family="sans-serif" font-size="11">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<line x1="{xs0}" y1="10" x2="{xs0}" y2="{Ht * s + 10:.0f}" stroke="#000" stroke-width="1"/>']
    for y0m, mod in segs:
        for e in mod["relief"] + mod["openings"]:
            yb = 10 + (Ht - y0m - e["y"]) * s
            yt = 10 + (Ht - y0m - e["y"] - e["h"]) * s
            x = xs0 - e["depth"] * s * 2
            dash = "" if e["measured"] else ' stroke-dasharray="3 2"'
            out.append(f'<rect x="{min(x, xs0):.1f}" y="{yt:.1f}" width="{abs(x - xs0):.1f}" height="{yb - yt:.1f}" '
                       f'fill="{D_GREY[e["D"]]}" stroke="#000" stroke-width="{D_STROKE[e["D"]]}"{dash}/>')
    if prof is not None:
        pts = " ".join(f"{xs0 - v * s * 2:.1f},{10 + (Ht - h) * s:.1f}" for h, v in prof if 0 <= h <= Ht)
        out.append(f'<polyline points="{pts}" fill="none" stroke="#d00" stroke-width="1"/>')
    out.append(f'<text x="5" y="{Ht * s + 45:.0f}">street ←  (x2 horizontal exaggeration) · red = Depth Pro max protrusion per row</text></svg>')
    open(os.path.join(dout, "side.svg"), "w", encoding="utf-8").write("\n".join(out))


# ------------------------------------------------------------------ main per building
def analyse(key):
    d2 = bdir2(key)
    need = ["rect.jpg", "rect.json", "stack.json", "depth.npz", "depth.json", "depth_rect.npz", "facade.json"]
    if not all(os.path.exists(os.path.join(d2, f)) for f in need):
        return None
    photo, bid = key.split("/")
    img = np.asarray(Image.open(os.path.join(d2, "rect.jpg")).convert("RGB"))
    H, W = img.shape[:2]
    R = jload(os.path.join(d2, "rect.json")); ST = jload(os.path.join(d2, "stack.json")); FA = jload(os.path.join(d2, "facade.json"))
    DJ = jload(os.path.join(d2, "depth.json"))
    z = np.load(os.path.join(d2, "depth.npz")); relief = z["relief"].astype(np.float32); step = int(z["step"])
    zr = np.load(os.path.join(d2, "depth_rect.npz"))
    meta = META[photo]
    full_wh = (meta["W"], meta["H"])
    Hm = np.asarray(R["H_full_to_rect"]); Hinv = np.linalg.inv(Hm)
    y_h = None
    if R.get("vp_source") != "fallback-quad":
        y_h, _ = horizon_rect_y(Hm, float(zr["f_full"]), full_wh)
    trunc = border_truncation(Hinv, W, H, full_wh)
    _, insts = load_instances(d2)
    M = class_masks(insts, W, H)
    M["_H"] = H
    ppm = float(FA["px_per_m"])
    # segments (floor lines from v2 cuts), roof addition region from the v2 manual span
    roof_y = ST.get("roof_y")
    mods = [(m["y0"], m["y1"]) for m in ST["modules"] if m["role"] not in ("fence",)]
    segs = sorted([(a, b) for a, b in mods if roof_y is None or a >= roof_y - 2], key=lambda t: -t[1])
    if not segs:
        return None          # e.g. a fence-only record: no building bands
    # labelled convention (v4/gt, TUNE set): the floor line is the slab, ~0.23 m above the v2 cut (window head)
    sh = int(round(SLAB_OFFSET_M * ppm))
    FB = ST.get("force_bands")            # v5 corner side face: slabs + roles copied from the main face
    mv = lambda y: y if (FB or y <= 2 or y >= H - 2 or (roof_y is not None and abs(y - roof_y) <= 2)) else max(1, y - sh)
    segs = [(mv(a), mv(b)) for a, b in segs]
    # a bottom band taller than 1.6 floors that contains a wall gap between opening rows holds two floors: split it
    if len(segs) >= 3 and not FB:
        from floorlines import opening_rows, lines_from_rows
        fh0 = float(np.median([b - a for a, b in segs[1:-1]]))
        a0, b0 = segs[0]
        if b0 - a0 > 1.6 * fh0:
            rows_ = opening_rows(M, W, H, ppm)
            gl = [g for g in lines_from_rows(rows_, 0.8, ppm)
                  if a0 + 0.6 * fh0 <= g <= b0 - 0.8 * ppm and g - a0 <= 1.4 * fh0]
            if not gl:
                # no opening row below (shopfront not detected as a row): slab ~0.4 m under the upper floor's sills
                gl = [int(rb + 0.4 * ppm) for rt, rb in rows_
                      if rt >= a0 - 0.1 * fh0 and a0 + 0.6 * fh0 <= rb + 0.4 * ppm <= min(b0 - 0.8 * ppm, a0 + 1.4 * fh0)]
            if gl:
                g = max(gl)          # the lowest gap: everything above it is the upper floor
                segs = [(g, b0), (a0, g)] + segs[1:]
    lay = [seg_layout(M, a, b, W) for a, b in segs]
    relief = detrend(relief, step, M, segs + ([(0, int(roof_y))] if roof_y else []), W, H)
    np.savez_compressed(os.path.join(bdir4(key), "relief_detrended.npz"), relief=relief.astype(np.float16), step=step)
    photo_img, _ = load_photo(photo, 0.25)
    wall = ~union(M, set(ELEM), H, W)
    lab = rgb_to_lab(img[segs[-1][0]:segs[-1][1]][wall[segs[-1][0]:segs[-1][1]]][::7]) if len(segs) else None
    above = above_evidence(photo_img, 0.25, Hinv, W, H, np.median(lab, 0) if lab is not None and len(lab) else None)
    roles, states, partial, fh, notes = assign_roles(segs, lay, ppm, y_h, trunc, above, roof_y is not None, M, W)
    if FB and len(FB["roles"]) == len(segs):
        roles, partial = list(FB["roles"]), list(FB["partial"])
        for r_ in ("B", "T"):
            if r_ in FB["states"]:
                states[r_] = FB["states"][r_]
        notes.append(f"corner side face: floor slabs and roles shared with {FB['from']} (v5)")

    sigma = float(DJ.get("wall_noise_sigma_m", 0.08))
    mid_idx = [i for i in range(len(segs)) if roles[i] == "M" and not partial[i]]
    labels, period = m_groups(lay, mid_idx) if mid_idx else ([], 0)
    bays, bay_score = bays_from(M, [segs[i] for i in (mid_idx or range(len(segs)))], W, ppm)

    modules = {}
    stack_out = []
    # B
    if states["B"] == "present":
        modules["B"] = module_geometry(img, M, relief, step, [segs[0]], W, ppm, 1, sigma, "B")
        stack_out.append({"role": "B", "state": "present", "module": "B", "partial": bool(trunc["bottom"]), "h_m": modules["B"]["h"]})
    else:
        stack_out.append({"role": "B", "state": states["B"]})
    # M group(s)
    if mid_idx:
        names = []
        for gpos in range(period):
            samp = [segs[mid_idx[j]] for j in range(len(mid_idx)) if j % period == gpos]
            nm = f"M{gpos + 1}"
            modules[nm] = module_geometry(img, M, relief, step, samp, W, ppm, bays, sigma, "M")
            names.append(nm)
        n_rep = len(mid_idx) // period
        part = [i for i in range(len(segs)) if roles[i] == "M" and partial[i]]
        # GN / elevation: unclear or partly seen floors are still floors -> drawn as the clear module (n_draw)
        stack_out.append({"role": "M", "state": "present", "group": names, "n": n_rep, "labels": labels,
                          "partial_floors": len(part), "n_draw": int(math.ceil((len(mid_idx) + len(part)) / period)),
                          "floor_h_m": round(fh / ppm, 2)})
    # T
    ti = [i for i in range(len(segs)) if roles[i] == "T"]
    if ti:
        modules["T"] = module_geometry(img, M, relief, step, [segs[ti[0]]], W, ppm, 1, sigma, "T")
        stack_out.append({"role": "T", "state": "present", "module": "T", "h_m": modules["T"]["h"]})
    elif states["T"] == "present":
        # roof line seen but no separate top band: default parapet (0.6 m wall + coping), flagged as not measured
        modules["T"] = {"unit_w": round(W / ppm, 3), "w": round(W / ppm, 3), "h": 0.6, "bays": 1, "samples": 0,
                        "bay_x0": [0.0], "depth_noise_m": None, "depth_thr_m": None, "default": True,
                        "grid": {"x": [0.0, round(W / ppm, 3)], "y": [0.0, 0.45, 0.6]}, "openings": [],
                        "relief": [{"cls": "ledge", "x": 0.0, "y": 0.45, "w": round(W / ppm, 3), "h": 0.15, "depth": 0.1,
                                    "D": "D+1", "measured": False, "src": "default", "support": 1.0}], "fixtures": []}
        stack_out.append({"role": "T", "state": "present", "module": "T", "h_m": 0.6, "geometry": "default parapet"})
    else:
        stack_out.append({"role": "T", "state": states["T"]})
    # A (roof addition: its own module, own statistics)
    if roof_y is not None and roof_y > 0.05 * ppm:
        modules["A"] = module_geometry(img, M, relief, step, [(0, int(roof_y))], W, ppm, 1, sigma, "A")
        stack_out.append({"role": "A", "state": "present", "module": "A", "h_m": modules["A"]["h"], "exists": True})
    else:
        stack_out.append({"role": "A", "state": states["A"], "exists": states.get("A_exists")})

    # Depth Pro envelope (max protrusion per row) for side view
    prof = []
    for yy in range(0, relief.shape[0], 4):
        row = relief[yy]
        row = row[np.isfinite(row)]
        if len(row) > 10:
            prof.append(((H - yy * step) / ppm, float(np.percentile(row, 97))))
    # scale check from the horizon (ground = rect bottom when B present and not cut)
    scale = {"ppm": ppm, "source": FA.get("scale_source")}
    if y_h is not None and states["B"] == "present" and not trunc["bottom"]:
        scale["camera_height_implied_m"] = round((H - y_h) / ppm, 2)
    B = {"id": key, "truncated": trunc, "bays": {"count": bays, "width_m": round(W / bays / ppm, 2), "score": round(bay_score, 2),
                                                 "manual_x_units": jload(os.path.join(V2, "x_units.json")).get(key)},
         "stack": stack_out, "corner": FA.get("corner"), "side_faces": FA.get("side_faces"),
         "material_scheme": scheme_from(d2), "signs": FA.get("signs", []),
         "evidence": {"horizon_y": None if y_h is None else round(y_h), "above_top": {"state": above[0], "sky_frac": round(above[1], 2), "dE": round(above[2], 1)},
                      "roles_v3": [m["role"] for m in ST["modules"]], "notes": notes, "scale": scale},
         "modules": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in modules.items()}}
    # where every band sits in the rect image (for GT evaluation)
    bands = []
    for i, (a, b) in enumerate(segs):
        mod = None
        if roles[i] == "B" and "B" in modules:
            mod = "B"
        elif roles[i] == "T" and "T" in modules:
            mod = "T"
        elif roles[i] == "M" and i in mid_idx:
            mod = f"M{mid_idx.index(i) % period + 1}"
        bands.append({"y0": int(a), "y1": int(b), "role": roles[i], "partial": bool(partial[i]), "module": mod})
    if roof_y is not None and "A" in modules:
        bands.append({"y0": 0, "y1": int(roof_y), "role": "A", "partial": False, "module": "A"})
    B["bands_px"] = bands
    B["px_per_m"] = ppm
    if DETREND_LOG:
        B["evidence"]["band_depth_offsets"] = list(DETREND_LOG)
    dout = bdir4(key)
    jdump(B, os.path.join(dout, "building.json"))
    write_svgs(dout, B, B["modules"], ppm)
    # side-profile guess dropped (user, 2026-12-01): side.svg is no longer written; old files are left alone
    qa(dout, img, segs, roles, partial, y_h, states, modules, ppm, W, notes, key)
    return B


def qa(dout, img, segs, roles, partial, y_h, states, modules, ppm, W, notes, key):
    im = Image.fromarray(img).convert("RGB")
    H = img.shape[0]
    pad = 900
    can = Image.new("RGB", (im.width + pad, max(H, 1200)), "white")
    can.paste(im, (0, 0))
    dr = ImageDraw.Draw(can, "RGBA")
    col = {"B": (255, 140, 0, 60), "M": (30, 144, 255, 45), "T": (160, 32, 240, 60)}
    for (a, b), r, p in zip(segs, roles, partial):
        dr.rectangle([0, a, W, b], fill=col[r], outline=(0, 0, 0, 255), width=3)
        dr.text((10, a + 8), f"{r}{' partial' if p else ''}", fill=(0, 0, 0, 255), font=FONT)
    if y_h is not None and -200 < y_h < H + 200:
        dr.line([0, y_h, W, y_h], fill=(0, 220, 220, 255), width=5)
        dr.text((W - 200, y_h - 34), "horizon", fill=(0, 150, 150, 255), font=FONT)
    tx = im.width + 20
    lines = [key, f"B {states['B']}  T {states['T']}  A {states['A']}"] + notes
    if y_h is not None and y_h >= H:
        lines.append(f"horizon {int(y_h - H)} px below photo")
    yy = 20
    for t in lines:
        for k in range(0, len(t), 40):
            dr.text((tx, yy), t[k:k + 40], fill=(0, 0, 0, 255), font=FONT); yy += 34
    can.save(os.path.join(dout, "qa.jpg"), quality=85)


def main():
    args = sys.argv[1:]
    if args == ["all"]:
        keys = sorted({os.path.relpath(os.path.dirname(p), OUT2).replace(os.sep, "/") for p in glob.glob(os.path.join(OUT2, "*", "*", "stack.json"))})
    else:
        keys = args or M1
    for k in keys:
        try:
            B = analyse(k)
        except Exception as ex:
            import traceback; traceback.print_exc(); print("FAILED", k, ex); continue
        if B is None:
            print("skip", k); continue
        st = " ".join(f"{e['role']}:{e['state'][:4]}" + (f"[{'+'.join(e['group'])}]x{e['n']}" if e.get("group") else "") for e in B["stack"])
        print(k, "| bays", B["bays"]["count"], "| ", st, "| v3", B["evidence"]["roles_v3"], flush=True)


if __name__ == "__main__":
    main()
