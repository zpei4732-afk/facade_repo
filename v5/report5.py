"""
v5 report (note v5 sections 4, 5, 8): one page per building instead of an 87-card scroll.

  python report5.py   -> v5/report/index.html + data.json + thumbs/
Open through the labelling server (it also stores the feedback):  http://127.0.0.1:8766/v5/report/index.html

Every facade with v4 outputs is listed; facades already run through v5 get the full page (clean facade, depth
levels, three.js model, material samples, feedback), the others show their v4 state and are marked "v4".
"""
import os, sys, glob, json, time, html
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "v4"))
os.environ["FACADE_V5"] = "1"
from common4 import *          # noqa

V5D = os.path.join(ROOT, "v5")
OUT5 = os.path.join(V5D, "out"); DATA5 = os.path.join(V5D, "data")
V4O = os.path.join(ROOT, "v4", "out"); V2O = os.path.join(ROOT, "v2", "out")
REP = os.path.join(V5D, "report"); TH = os.path.join(REP, "thumbs")
os.makedirs(TH, exist_ok=True)
ANN = {}
for f in sorted(glob.glob(os.path.join(ROOT, "annotations", "batch*.json"))):
    ANN.update(json.load(open(f, encoding="utf-8")))
CLS_ZH = {"balcony_slab": "陽台板", "canopy": "雨庇", "ledge": "線板", "balcony_wall": "陽台矮牆", "fin": "鰭板", "pilaster": "壁柱",
          "panel": "凸出牆面", "recess": "凹入", "planter": "花台", "column": "柱", "frame": "窗框飾", "block": "裝飾塊",
          "slab": "樓板帶", "water_tank": "水塔"}
INFILL_ZH = {"I_window": "窗", "I_window_arch": "拱窗", "I_door": "門", "I_storefront": "店面", "I_shutter": "鐵捲門", "I_slot": "通風孔"}
F_ZH = {"F_ac": "冷氣", "F_sign": "招牌", "F_letters": "立體字", "F_awning": "雨遮", "F_pipe": "管線", "F_railing": "欄杆",
        "F_shutter_box": "捲箱", "F_grille": "鐵窗"}


def rel(p):
    return os.path.relpath(p, REP).replace(os.sep, "/")


def opt(p):
    return rel(p) if os.path.exists(p) else None


def thumb(src, key):
    dst = os.path.join(TH, key.replace("/", "__") + ".jpg")
    if os.path.exists(src) and (not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(src)):
        im = Image.open(src).convert("RGB"); im.thumbnail((260, 340)); im.save(dst, quality=80)
    return rel(dst) if os.path.exists(dst) else None


def jl(p):
    return jload(p) if os.path.exists(p) else None


def module_summary(name, m, mats, clean, tex, chk_excl):
    ops = m["openings"]
    per_bay = len(ops)
    kinds = {}
    for o in ops:
        k = INFILL_ZH.get(o["infill"], o["infill"]) + ("(拱)" if o["shape"] == "arch" else "(圓)" if o["shape"] == "circle" else "")
        kinds[k] = kinds.get(k, 0) + 1
    layout = f"{m['bays']} 開間 × {per_bay} 開口" + ("：" + "、".join(f"{k}×{v}" if v > 1 else k for k, v in kinds.items()) if kinds else "")
    if any(o.get("surround") for o in ops):
        layout += "；窗框飾"
    blocks = m.get("depth_blocks")
    src = blocks if blocks is not None else [e for e in m["relief"] if e.get("measured")]
    dd = {}
    for e in src:
        k = f"{CLS_ZH.get(e['cls'], e['cls'])} {e['D']}"
        dd[k] = dd.get(k, 0) + 1
    depth = "、".join(f"{k}" + (f" ×{v}" if v > 1 else "") for k, v in sorted(dd.items(), key=lambda kv: kv[0])) or "平面 (無 ≥ 6 cm 凹凸)"
    fx = {}
    for f in m.get("fixtures", []):
        z = F_ZH.get(f["type"], f["type"]); fx[z] = fx.get(z, 0) + 1
    return {"name": name, "role": name[0], "h": m["h"], "w": m["w"], "bays": m["bays"], "samples": m["samples"],
            "default": bool(m.get("default")), "layout": layout, "depth": depth,
            "mandatory": sum(1 for e in (blocks or []) if e.get("mandatory")),
            "fixtures": fx, "materials": mats, "clean": clean, "texture": tex, "excluded": name in chk_excl}


def record(key):
    photo, bid = key.split("/")
    d5o, d5d = os.path.join(OUT5, photo, bid), os.path.join(DATA5, photo, bid)
    v5 = os.path.exists(os.path.join(d5o, "clean.jpg"))
    do = d5o if v5 else os.path.join(V4O, photo, bid)
    di = d5d if v5 else os.path.join(V2O, photo, bid)
    B = jl(os.path.join(do, "building.json"))
    if not B:
        return None
    img = os.path.join(di, "rect.jpg")
    W, H = Image.open(img).size
    name = next((b.get("name", "") for b in ANN.get(photo, {}).get("buildings", []) if b["id"] == bid), "")
    light = ANN.get(photo, {}).get("light", "")
    MJ = jl(os.path.join(do, "materials.json")) or {"modules": [], "elements": []}
    CJ = jl(os.path.join(do, "clean.json")) or {}
    TJ = jl(os.path.join(do, "textures.json")) or {}
    chk = B.get("checks") or {}
    mats = {}
    for md in MJ["modules"]:
        L = []
        for kk, t in sorted(enumerate(md["materials"]), key=lambda kt: -kt[1]["share"])[:4]:
            s = t.get("sample")
            L.append({"id": f"{key}|{md['role']}|{kk}", "hex": t["mean"]["hex"], "munsell": t["mean"]["munsell"], "share": t["share"], "lab": t["mean"]["lab"],
                      "period_mm": t.get("period_mm"), "joint": (t.get("body_joint") or [{}, {}])[-1].get("hex"),
                      "name": t.get("name"), "sample": rel(os.path.join(do, s["file"])) if s else None,
                      "tile": rel(os.path.join(do, s["tile"])) if s else None, "size_m": s and s["size_m"],
                      "px_per_m": s and s.get("native_px_per_m")})
        mats[md["role"]] = L
    mods = []
    order = ["B"] + sorted(k for k in B["modules"] if k.startswith("M")) + ["T", "A"]
    for nm in order:
        if nm in B["modules"]:
            tx = TJ.get(nm, {})
            mods.append(module_summary(nm, B["modules"][nm], mats.get(nm, []), (CJ.get("modules") or {}).get(nm),
                                       rel(os.path.join(do, tx["file"])) if tx.get("file") else None, set(chk.get("exclude_modules", []))))
    st = []
    for e in B["stack"]:
        st.append({"role": e["role"], "state": e["state"], "group": e.get("group"), "module": e.get("module"),
                   "n": e.get("n"), "n_draw": e.get("n_draw"), "exists": e.get("exists")})
    s5 = jl(os.path.join(do, "score5.json")) if v5 else None
    s4 = (jl(os.path.join(ROOT, "v4", "score.json")) or {}).get(key)
    gt = (jl(os.path.join(V5D if v5 else os.path.join(ROOT, "v4"), "gt_eval.json")) or {}).get(key)
    cor_d = jl(os.path.join(d5d, "corner.json"))
    fa = jl(os.path.join(V2O, photo, bid, "facade.json")) or {}
    sil = jl(os.path.join(d5d, "silhouette.json")) if v5 else None
    stk = jl(os.path.join(V2O, photo, bid, "stack.json")) or {}
    # confidence light
    reasons = []
    lvl = 2
    if not v5:
        reasons.append("尚未跑 v5 (只有 v4 結果)"); lvl = min(lvl, 1)
    if chk.get("level") == "fail":
        reasons += [c["msg"] for c in chk["items"] if c["level"] == "fail"]; lvl = 0
    elif chk.get("level") == "warn":
        reasons += [c["msg"] for c in chk["items"] if c["level"] == "warn"]; lvl = min(lvl, 1)
    if s5:
        if s5.get("level_agree") is not None and s5["level_agree"] < 0.6:
            reasons.append(f"3D 與深度層級一致 {s5['level_agree']:.0%} (< 60 %)"); lvl = 0
        elif s5.get("level_agree") is not None and s5["level_agree"] < 0.8:
            reasons.append(f"3D 與深度層級一致 {s5['level_agree']:.0%} (< 80 %)"); lvl = min(lvl, 1)
        if s5.get("mandatory_total") and s5["mandatory_found"] < s5["mandatory_total"]:
            reasons.append(f"≥ 30 cm 結構只建出 {s5['mandatory_found']}/{s5['mandatory_total']}"); lvl = 0
    for nm, c in (CJ.get("modules") or {}).items():
        if not c.get("palette_ok", True):
            reasons.append(f"{nm} 模型補洞 {c['model']:.0%} > 30 %：不進色票"); lvl = min(lvl, 1)
    thumb_src = img
    rec = {
        "key": key, "photo": photo, "id": bid, "name": name, "light": light, "night": "夜" in light, "v5": v5,
        "size": [W, H], "ppm": B["px_per_m"], "bands": B["bands_px"], "stack": st,
        "bays": B["bays"], "modules": mods, "slots": B.get("material_slots") or {}, "checks": chk.get("items", []), "score5": s5, "score4": s4, "gt": gt,
        "method": stk.get("method"), "same_as": stk.get("same_as"),
        "corner": {"annotated": fa.get("corner"), "side_faces": fa.get("side_faces"), "detected": cor_d and cor_d["sides"],
                   "built": B.get("v5_corner_built")},
        "silhouette": sil, "levels": B.get("levels"), "evidence_notes": B["evidence"].get("notes", []),
        "elev_simplified": (B.get("elevation5") or {}).get("simplified"),
        "conf": {"level": ["red", "yellow", "green"][lvl], "reasons": reasons},
        "thumb": thumb(thumb_src, key),
        "img": {"orig": rel(img), "wide": opt(os.path.join(d5d, "silhouette.jpg")) if v5 else None,
                "clean": opt(os.path.join(do, "clean.jpg")), "cleanSrc": opt(os.path.join(do, "clean_src.png")),
                "levels": opt(os.path.join(do, "levels_stack.png")), "levelsPix": opt(os.path.join(do, "levels.png")),
                "relief": opt(os.path.join(do, "relief5.png")),
                "elev": opt(os.path.join(do, "elevation5.svg")) or opt(os.path.join(do, "elevation.svg")),
                "elevType": opt(os.path.join(do, "elevation5_type.svg")), "overlay": opt(os.path.join(do, "elev_overlay.svg")),
                "gnFront": opt(os.path.join(do, "gn_front.png")), "gn34": opt(os.path.join(do, "gn_34.png")),
                "glb": opt(os.path.join(do, "model.glb")), "glbMeta": jl(os.path.join(do, "model.json")),
                "levelDiff": opt(os.path.join(do, "level_diff.png")), "corner": opt(os.path.join(d5d, "corner.jpg"))},
    }
    return rec


def stats(recs):
    """per building (same_as counted once), modules failing the sanity checks left out, night photos kept for geometry"""
    seen = set(); out = {"floors": [], "width": [], "floor_h": [], "has_A": [], "roles": {}, "types": {}, "group": [], "n": 0}
    for r in recs:
        ident = r["same_as"] or r["key"]
        if ident in seen or r["corner"]["annotated"]:
            continue
        seen.add(ident); out["n"] += 1
        excl = {m["name"] for m in r["modules"] if m["excluded"]}
        st = {e["role"]: e for e in r["stack"]}
        M = st.get("M", {})
        nM = (M.get("n_draw") or M.get("n") or 0) * len(M.get("group") or []) if M.get("group") else 0
        out["floors"].append(nM + (st["B"]["state"] == "present") + (st["T"]["state"] == "present"))
        ws = [m["w"] for m in r["modules"] if m["name"] not in excl]
        if ws:
            out["width"].append(round(max(ws), 2))
        for m in r["modules"]:
            if m["role"] == "M" and m["name"] not in excl and not m["default"]:
                out["floor_h"].append(round(m["h"], 2))
        if st.get("A", {}).get("exists") is not None:
            out["has_A"].append(int(bool(st["A"]["exists"])))
        for role in ("B", "T"):
            s = st.get(role, {}).get("state", "?")
            out["roles"].setdefault(role, {}).setdefault(s, 0); out["roles"][role][s] += 1
        if M.get("group"):
            out["group"].append(len(M["group"]))
    return out


def main():
    keys = sorted({os.path.relpath(os.path.dirname(p), V4O).replace(os.sep, "/") for p in glob.glob(os.path.join(V4O, "*", "*", "building.json"))}
                  | {os.path.relpath(os.path.dirname(p), OUT5).replace(os.sep, "/") for p in glob.glob(os.path.join(OUT5, "*", "*", "building.json"))})
    recs = []
    for k in keys:
        try:
            r = record(k)
            if r:
                recs.append(r)
        except Exception as ex:
            import traceback; traceback.print_exc(); print("FAILED", k, ex)
    gte = jl(os.path.join(V5D, "gt_eval.json")) or jl(os.path.join(ROOT, "v4", "gt_eval.json")) or {}
    ce = jl(os.path.join(V5D, "corner_eval.json")) or {}
    s5 = [r["score5"]["level_agree"] for r in recs if r["score5"] and r["score5"].get("level_agree") is not None]
    mand = [(r["score5"]["mandatory_found"], r["score5"]["mandatory_total"]) for r in recs if r["score5"]]
    fb = {}
    for f in glob.glob(os.path.join(V5D, "feedback", "*.json")):
        J = json.load(open(f, encoding="utf-8"))
        for m, v in (J.get("modules") or {}).items():
            fb[v.get("verdict")] = fb.get(v.get("verdict"), 0) + 1
    head = {"version": "v5 (立面分析 v5 改版 note)", "generated": time.strftime("%Y-%m-%d %H:%M"),
            "source": "照片 50 張 → 86 個立面；v5 已跑：" + ", ".join(r["key"] for r in recs if r["v5"]),
            "n": len(recs), "n_v5": sum(r["v5"] for r in recs),
            "level_agree_mean": round(float(np.mean(s5)), 3) if s5 else None,
            "mandatory": f"{sum(a for a, _ in mand)}/{sum(b for _, b in mand)}" if mand else None,
            "gt_tune": gte.get("_tune"), "gt_heldout": gte.get("_heldout"), "corner_eval": ce.get("summary"),
            "feedback": fb, "stats": stats(recs)}
    from report_online5 import clean_nan          # NaN is not JSON: the browser would refuse the whole file
    json.dump(clean_nan({"head": head, "items": recs}), open(os.path.join(REP, "data.json"), "w", encoding="utf-8"),
              ensure_ascii=False, allow_nan=False)
    tpl = open(os.path.join(V5D, "report_template.html"), encoding="utf-8").read()
    open(os.path.join(REP, "index.html"), "w", encoding="utf-8").write(tpl)
    print("report:", len(recs), "facades,", head["n_v5"], "v5;", "level agree mean", head["level_agree_mean"], "mandatory", head["mandatory"])


if __name__ == "__main__":
    main()
