"""
Score v4 against hand labels (doc v4 section 9).   python gt_eval.py  -> v4/gt_eval.json

GT files: v4/gt/<photo>__<id>.json written by label_tool.html (rect-pixel coordinates).
  floor line error   each GT floor line -> nearest predicted band edge (m); median     target < 0.10 m
  B / T state        predicted state == GT state                                        target >= 95 %
  bays               predicted == GT
  group              predicted M sequence (M1,M1.. / M1,M2..) == GT sequence             target >= 90 %
  openings           predicted openings placed back in the rect vs GT boxes, IoU > 0.5  target P, R >= 0.85
"""
import os, glob, json
import numpy as np
from common4 import *


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


import cv2


def raster(o, x0, y0, w, h):
    """shape {x0,y0,x1,y1,shape,pts} -> bool mask on the canvas [x0, x0+w) x [y0, y0+h)"""
    m = np.zeros((h, w), np.uint8)
    a, b, c, d = o["box"]
    X0, Y0, X1, Y1 = int(a - x0), int(b - y0), int(c - x0), int(d - y0)
    sh = o.get("shape", "rect")
    if sh == "circle":
        cv2.ellipse(m, ((X0 + X1) // 2, (Y0 + Y1) // 2), (max(1, (X1 - X0) // 2), max(1, (Y1 - Y0) // 2)), 0, 0, 360, 1, -1)
    elif sh == "arch":
        r = (X1 - X0) // 2
        cv2.rectangle(m, (X0, Y0 + r), (X1, Y1), 1, -1)
        cv2.ellipse(m, (X0 + r, Y0 + r), (max(1, r), max(1, r)), 0, 180, 360, 1, -1)
    elif sh == "poly" and o.get("pts"):
        cv2.fillPoly(m, [np.int32([[p[0] - x0, p[1] - y0] for p in o["pts"]])], 1)
    else:
        cv2.rectangle(m, (X0, Y0), (X1, Y1), 1, -1)
    return m.astype(bool)


def shape_iou(p, g):
    if iou(p["box"], g["box"]) <= 0.1:
        return 0.0
    x0 = int(min(p["box"][0], g["box"][0])) - 2; y0 = int(min(p["box"][1], g["box"][1])) - 2
    x1 = int(max(p["box"][2], g["box"][2])) + 2; y1 = int(max(p["box"][3], g["box"][3])) + 2
    a, b = raster(p, x0, y0, x1 - x0, y1 - y0), raster(g, x0, y0, x1 - x0, y1 - y0)
    return float((a & b).sum() / max(1, (a | b).sum()))


def predicted_openings(B):
    ppm = B["px_per_m"]
    out = []
    for band in B["bands_px"]:
        m = B["modules"].get(band["module"]) if band["module"] else None
        if not m:
            continue
        ybot = band["y1"]
        hscale = (band["y1"] - band["y0"]) / (m["h"] * ppm)
        for b in range(m["bays"]):
            ox = (m.get("bay_x0") or [b * m["unit_w"] for b in range(m["bays"])])[b]
            for o in m["openings"]:
                x0 = (ox + o["x"]) * ppm; x1 = x0 + o["w"] * ppm
                y1 = ybot - o["y"] * ppm * hscale; y0 = y1 - o["h"] * ppm * hscale
                out.append({"box": (x0, y0, x1, y1), "shape": o["shape"]})
    return out


def parse_group(s):
    """'M1*3' -> [M1,M1,M1];  'M1,M2*2' -> [M1,M2,M2];  'M1,M1,M1' -> as is  (bottom -> top)"""
    out = []
    for tok in s.replace(" ", "").split(","):
        if not tok:
            continue
        if "*" in tok:
            nm, k = tok.split("*")
            out += [nm] * int(k)
        else:
            out.append(tok)
    return out


def canon(seq):
    """relabel by first appearance so M2,M2,M1 and M1,M1,M2 compare as the same pattern"""
    m = {}
    return [m.setdefault(s, f"T{len(m)}") for s in seq]


def main():
    res = {}
    for f in sorted(glob.glob(os.path.join(HERE, "gt", "*.json"))):
        G = jload(f)
        key = G["key"]
        pb = os.path.join(OUT4, *key.split("/"), "building.json")
        if not os.path.exists(pb):
            continue
        B = jload(pb)
        ppm = B["px_per_m"]
        rj5 = os.path.join(os.path.dirname(OUT4), "data", *key.split("/"), "rect.json")
        if os.environ.get("FACADE_V5") == "1" and os.path.exists(rj5):
            # labels were drawn on the v2 rect; the v5 frame is the same picture shifted down by the top extension
            e = int((jload(rj5).get("v5") or {}).get("shift_y", 0))
            G = dict(G); G["floor_lines"] = [y + e for y in G["floor_lines"]]
            G["openings"] = [dict(o, y=o["y"] + e, pts=[[p[0], p[1] + e] for p in o["pts"]] if o.get("pts") else o.get("pts"))
                             for o in G["openings"]]
            G["image_size"] = [G["image_size"][0], G["image_size"][1] + e]
        st = {e["role"]: e for e in B["stack"]}
        edges = sorted({b["y0"] for b in B["bands_px"]} | {b["y1"] for b in B["bands_px"]})
        fl = [min(abs(e - y) for e in edges) / ppm for y in G["floor_lines"]] if edges else []
        pred = predicted_openings(B)
        gtb = [{"box": (o["x"], o["y"], o["x"] + o["w"], o["y"] + o["h"]),
                "shape": "arch" if o["type"] == "arch" else (o.get("shape") or "rect"), "pts": o.get("pts")}
               for o in G["openings"] if o["type"] != "recess"]
        # labels cover only some floors: precision counts predictions in floors (between GT floor lines)
        # that contain at least one labelled opening
        gl_ = sorted([0] + list(G["floor_lines"]) + [G["image_size"][1]])
        lab_band = lambda yc: next((i for i in range(len(gl_) - 1) if gl_[i] <= yc < gl_[i + 1]), None)
        labelled = {lab_band((g["box"][1] + g["box"][3]) / 2) for g in gtb}
        pred_all = pred
        pred = [p for p in pred if lab_band((p["box"][1] + p["box"][3]) / 2) in labelled]
        tp_p = sum(1 for p in pred if any(shape_iou(p, g) > 0.5 for g in gtb))
        tp_g = sum(1 for g in gtb if any(shape_iou(p, g) > 0.5 for p in pred))
        # shape agreement on matched pairs (arch / circle / rect / other)
        pairs = [(p, g) for g in gtb for p in pred if shape_iou(p, g) > 0.5]
        shape_acc = (float(np.mean([(p["shape"] == g["shape"]) or (g["shape"] == "poly" and p["shape"] not in ("rect",))
                                    for p, g in pairs])) if pairs else None)
        seq = []
        if st.get("M", {}).get("group"):
            seq = (st["M"]["group"] * st["M"]["n"])
        gseq = parse_group(G.get("group", ""))
        r = {"floor_err_med_m": round(float(np.median(fl)), 3) if fl else None,
             "n_floor_lines_gt": len(G["floor_lines"]), "n_band_edges_pred": len(edges),
             "B": f'{st["B"]["state"]}/{G["states"]["B"]}', "T": f'{st["T"]["state"]}/{G["states"]["T"]}',
             "A": f'{st["A"]["state"]}/{G["states"]["A"]}',
             "B_ok": st["B"]["state"] == G["states"]["B"], "T_ok": st["T"]["state"] == G["states"]["T"],
             "A_ok": st["A"]["state"] == G["states"]["A"],
             # only labels saved with the new tool carry an intended bay count (old files all had the default 1)
             "bays": f'{B["bays"]["count"]}/{G["bays"] if G.get("bays_set") else "-"}',
             "bays_ok": (B["bays"]["count"] == G["bays"]) if G.get("bays_set") else None,
             "shape_acc": shape_acc,
             "M_pred": ",".join(seq), "M_gt": ",".join(gseq),
             "nM_ok": len(seq) == len(gseq) if gseq else None,
             "group_ok": canon(seq) == canon(gseq) if gseq else None,
             "open_P": round(tp_p / max(1, len(pred)), 3) if gtb else None,
             "open_R": round(tp_g / max(1, len(gtb)), 3) if gtb else None,
             "n_pred": len(pred), "n_gt": len(gtb)}
        res[key] = r
        print(key, r)
    TUNE = {"IMG_0688/B1", "IMG_0912/B2", "IMG_0815/B1", "IMG_0815/B1s", "IMG_0938/B1", "IMG_0944/B1", "IMG_0255/B1", "IMG_0816/B1"}
    if res:
        for name, sel in (("_all", lambda k: True), ("_tune", lambda k: k in TUNE), ("_heldout", lambda k: k not in TUNE)):
            R = [r for k, r in res.items() if not k.startswith("_") and sel(k)]
            mean = lambda k: (round(float(np.mean([r[k] for r in R if r[k] is not None])), 3)
                              if any(r[k] is not None for r in R) else None)
            agg = {"n": len(R),
                   "floor_err_med_m": round(float(np.median([r["floor_err_med_m"] for r in R if r["floor_err_med_m"] is not None])), 3),
                   "B_acc": mean("B_ok"), "T_acc": mean("T_ok"), "A_acc": mean("A_ok"),
                   "BT_state_acc": round(float(np.mean([r["B_ok"] for r in R] + [r["T_ok"] for r in R])), 3),
                   "bays_acc": mean("bays_ok"), "nM_acc": mean("nM_ok"), "group_acc": mean("group_ok"),
                   "open_P": mean("open_P"), "open_R": mean("open_R")}
            res[name] = agg
            print(name, agg)
    else:
        print("no GT files in", os.path.join(HERE, "gt"))
    jdump(res, os.path.join(os.path.dirname(OUT4), "gt_eval.json"))


if __name__ == "__main__":
    main()
