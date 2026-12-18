"""Shape fitting + shadow-aware material regions shared by modules / materials (v3)."""
import math
import numpy as np, cv2
from sklearn.cluster import KMeans
from common import rgb_to_lab


def corner_empty(m, frac=0.28):
    h, w = m.shape
    c = max(2, int(frac * min(h, w)))
    e = []
    for cy, cx in ((0, 0), (0, w - c), (h - c, 0), (h - c, w - c)):
        e.append(1 - m[cy:cy + c, cx:cx + c].mean())
    return np.array(e), c  # TL, TR, BL, BR


def fit_shape(m, cls, ppm):
    """Return (shape, r_px). shape in rect | rounded | arch | circle | capsule. Conservative: rect unless evident."""
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    h, w = m.shape
    if h < 6 or w < 6:
        return "rect", 0.0
    fill = m.mean()
    e, c = corner_empty(m)
    asp = w / h
    # circle / round opening
    if cls in ("window", "opening") and 0.85 < asp < 1.18 and 0.72 < fill < 0.83 and e.min() > 0.5 and e.std() < 0.1:
        yy, xx = np.mgrid[0:h, 0:w]
        ell = ((xx - (w - 1) / 2) / (w / 2)) ** 2 + ((yy - (h - 1) / 2) / (h / 2)) ** 2 <= 1
        if (ell & m).sum() / max(1, (ell | m).sum()) > 0.88:
            return "circle", min(w, h) / 2
    # arch: the mask must match an ideal round-headed template clearly better than the plain rectangle
    if h > 0.6 * w and e[2] < 0.15 and e[3] < 0.15:
        r = w / 2
        yy, xx = np.mgrid[0:h, 0:w]
        tmpl = (yy >= r) | (((xx - (w - 1) / 2) / r) ** 2 + ((yy - r) / r) ** 2 <= 1)
        iou_arch = (tmpl & m).sum() / max(1, (tmpl | m).sum())
        if iou_arch > fill + 0.03:
            return "arch", r
    # capsule (slots / rounded bars): long thin with all four corners cut
    if cls in ("slot",) or (asp > 3.5 and e.min() > 0.3):
        if e.min() > 0.2:
            return "capsule", h / 2
        return "rect", 0.0
    # rounded rectangle: only for frames / grilles / openings with strong, consistent evidence
    if cls in ("grille", "frame") and e.min() > 0.35 and e.std() < 0.12 and fill < 0.9 \
            and min(w, h) / ppm > 0.4:
        r = math.sqrt(e.mean() * c * c / (1 - math.pi / 4))
        return "rounded", min(r, min(w, h) / 2)
    return "rect", 0.0


def hue(lab):
    return math.degrees(math.atan2(lab[2], lab[1]))


def shadow_groups(cent, sizes):
    """Union-find over KMeans centres: merge near colours and 'same material in shadow'."""
    k = len(cent)
    parent = list(range(k))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            a, b = cent[i], cent[j]  # a darker candidate, b lit
            if a[0] >= b[0]:
                continue
            ca, cb = math.hypot(a[1], a[2]), math.hypot(b[1], b[2])
            same_hue = (ca < 6 and cb < 8) or (abs((hue(a) - hue(b) + 180) % 360 - 180) < 28)
            near = np.linalg.norm(np.asarray(a) - np.asarray(b)) < 9
            shadow = same_hue and 8 < b[0] - a[0] < 55 and (cb < 4 or 0.3 < ca / max(cb, 1e-3) < 1.7)
            if near or shadow:
                parent[root(i)] = root(j)
    groups = {}
    for i in range(k):
        groups.setdefault(root(i), []).append(i)
    # representative = lit (largest L) member, weighted by size for colour
    return groups


def material_map(img, valid, P=10, kmax=6):
    """Patch clustering of wall pixels -> label grid (per-pixel map), shadow merged.
    Returns label map (-1 = not wall), list of {lit_lab, pixels, members}."""
    H, W = valid.shape
    lab = rgb_to_lab(img.reshape(-1, 3)).reshape(H, W, 3)
    feats, cells = [], []
    for y in range(0, H - P + 1, P):
        for x in range(0, W - P + 1, P):
            v = valid[y:y + P, x:x + P]
            if v.mean() < 0.6:
                continue
            L = lab[y:y + P, x:x + P][v]
            feats.append([L[:, 0].mean(), L[:, 1].mean(), L[:, 2].mean(), L[:, 0].std()])
            cells.append((y, x))
    lm = np.full((H, W), -1, np.int32)
    if len(feats) < 12:
        return lm, [], lab
    F = np.asarray(feats)
    k = int(min(kmax, max(2, len(F) // 30)))
    Fz = F.copy(); Fz[:, 0] *= 0.6; Fz[:, 3] *= 0.5
    km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(Fz)
    cent = [F[km.labels_ == i, :3].mean(0) for i in range(k)]
    sizes = [int((km.labels_ == i).sum()) for i in range(k)]
    groups = shadow_groups(cent, sizes)
    gid = {}
    mats = []
    # spatial cohesion of each KMeans member on the patch grid: shadows are coherent blobs,
    # tonal variation of one material (mixed bricks, mosaic) is scattered
    gy = {y: i for i, y in enumerate(sorted(set(c[0] for c in cells)))}
    gx = {x: i for i, x in enumerate(sorted(set(c[1] for c in cells)))}
    grid = np.full((len(gy), len(gx)), -1, np.int32)
    for t, (y, x) in enumerate(cells):
        grid[gy[y], gx[x]] = km.labels_[t]
    coh = {}
    for m in range(k):
        ys, xs = np.where(grid == m)
        same = tot = 0
        for yy, xx in zip(ys, xs):
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                a, b = yy + dy, xx + dx
                if 0 <= a < grid.shape[0] and 0 <= b < grid.shape[1] and grid[a, b] >= 0:
                    tot += 1
                    same += grid[a, b] == m
        coh[m] = same / max(1, tot)
    shadow_members = set()
    for gi, (r, mem) in enumerate(sorted(groups.items(), key=lambda kv: -sum(sizes[m] for m in kv[1]))):
        for m in mem:
            gid[m] = gi
        lit = max(mem, key=lambda m: cent[m][0] if sizes[m] > 0.15 * max(sizes[x] for x in mem) else -1)
        sh = [m for m in mem if cent[m][0] < cent[lit][0] - 8 and m != lit and coh[m] > 0.6]
        shadow_members |= set(sh)
        mats.append({"lit_lab": cent[lit].tolist(), "members": mem, "n": sum(sizes[m] for m in mem),
                     "shadow_merged": bool(sh)})
    shadow_px = np.zeros((H, W), bool)
    for t, (y, x) in enumerate(cells):
        lm[y:y + P, x:x + P] = gid[km.labels_[t]]
        if km.labels_[t] in shadow_members:
            shadow_px[y:y + P, x:x + P] = True
    lm[~valid] = -1
    material_map.shadow = shadow_px & valid
    return lm, mats, lab
