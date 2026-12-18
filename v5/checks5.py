"""
v5 step 5 (note v5 section 7, A-K): sanity ranges and consistency checks. Writes building.json["checks"].

  A  module height ranges  B 2.4-6 m, M 2.5-4.5 m, T 0.3-2 m, A 1.8-4.5 m      fail -> module not in the library
  B  top band holding a window row (a whole floor wrapped into T)               warn
  C  scale cues printed side by side: floor prior, horizon (camera 1.5 m), door / storefront height, tile period
  D  Munsell: neutral notation on a clearly chromatic colour                     warn (fixed in v2 materials.munsell)
  E  dark colours (L* < 20: shadow / glass reflection) never enter guideline palettes  (info: count)
  F  same building in several photos (same_as) counts once in statistics        identity key
  G  night photos: geometry yes, palettes no
  H  wall material hardly visible (< 10 % of the module)                         warn
  I  no repeating floor found with >= 3 middle floors                           warn
  K  "- 複製" photo files: byte-identical copies of another photo?               global, v5/checks_global.json

  python checks5.py [keys...]      (FACADE_V5=1 -> v5/out, else v4/out; default: every building.json there)
"""
import os, sys, glob, json, hashlib
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "v4"))
from common4 import *          # noqa

RANGES = {"B": (2.4, 6.0), "M": (2.5, 4.5), "T": (0.3, 2.0), "A": (1.8, 6.0)}   # A: one set-back storey + its roof
DOOR_H = {"I_door": 2.1, "I_storefront": 2.6, "I_shutter": 2.8}
TILES_MM = {"二丁掛 60": 60, "二丁掛 227": 227, "小口磚 108": 108, "馬賽克 25": 25, "馬賽克 45": 45, "方磚 100": 100}
ANN = {}
for f in sorted(glob.glob(os.path.join(ROOT, "annotations", "batch*.json"))):
    ANN.update(json.load(open(f, encoding="utf-8")))


def check(key, B, d_out):
    photo, bid = key.split("/")
    out = []
    excl = []

    def add(code, level, msg, **vals):
        out.append({"code": code, "level": level, "msg": msg, **({"values": vals} if vals else {})})
    # A
    for nm, m in B["modules"].items():
        lo, hi = RANGES[nm[0]]
        if m.get("default"):
            continue
        if not lo <= m["h"] <= hi:
            if 0.95 * lo <= m["h"] <= 1.05 * hi:
                add("A", "warn", f"{nm} 高 {m['h']:.2f} m 在 {lo}–{hi} m 邊緣 (差 < 5 %)", module=nm, h=m["h"])
            else:
                add("A", "fail", f"{nm} 高 {m['h']:.2f} m 不在 {lo}–{hi} m：疑似分層錯誤，不進型別庫與統計", module=nm, h=m["h"])
                excl.append(nm)
    # A2: two neighbouring middle floors, one tall and one short, adding up to two normal floors -> slab misplaced
    mb = [b for b in B["bands_px"] if b["role"] == "M" and b.get("module")]
    hs = [(b["y1"] - b["y0"]) / B["px_per_m"] for b in mb]
    if len(hs) >= 3:
        med = float(np.median(hs))
        for i in range(len(hs) - 1):
            a, b_ = hs[i], hs[i + 1]
            if abs(a - b_) > 0.6 and abs(a + b_ - 2 * med) < 0.25 * med:
                add("A2", "warn", f"相鄰中層 {mb[i]['module']} {a:.2f} m / {mb[i + 1]['module']} {b_:.2f} m，合計約兩層 ({2 * med:.1f} m)："
                                  "中間的樓板線位置可疑 (會讓重複判斷失敗)", heights=[round(a, 2), round(b_, 2)])
    # B
    T = B["modules"].get("T")
    if T and not T.get("default"):
        win = [o for o in T["openings"] if o["infill"] in ("I_window", "I_window_arch") and o["h"] >= 0.6]
        if sum(o["w"] for o in win) > 0.3 * T["w"] and T["h"] > 2.0:
            add("B", "warn", f"頂部 T 有窗列 (窗寬合計 {sum(o['w'] for o in win):.1f} m)、高 {T['h']:.2f} m：可能包了一整層", h=T["h"])
    # depth bias per floor (Depth Pro pushes high floors away): removed per band, reported
    offs = [o for o in (B["evidence"].get("band_depth_offsets") or []) if abs(o["offset_m"]) > 0.3]
    if offs:
        add("Z", "info", "Depth Pro 逐層偏差 > 0.3 m 已扣除 (仰拍高樓常見)：" + "、".join(f"{o['offset_m']:+.2f} m" for o in offs))
    # C scale cues
    ppm = B["px_per_m"]
    sc = B["evidence"]["scale"]
    cues = {"used": f"{sc.get('source')} ({ppm:.0f} px/m)"}
    if sc.get("camera_height_implied_m"):
        k = CAM_H / sc["camera_height_implied_m"]
        cues["horizon"] = {"camera_h_m": sc["camera_height_implied_m"], "scale_factor": round(k, 2)}
    Bm = B["modules"].get("B")
    if Bm:
        hs = [(o["infill"], o["h"]) for o in Bm["openings"] if o["infill"] in DOOR_H and o["y"] < 0.4]
        if hs:
            inf, h = max(hs, key=lambda t: t[1])
            cues["door"] = {"infill": inf, "h_m": h, "assumed_m": DOOR_H[inf], "scale_factor": round(DOOR_H[inf] / h, 2)}
    mp = os.path.join(d_out, "materials.json")
    if os.path.exists(mp):
        per = [p for md in jload(mp)["modules"] for t in md["materials"][:1] for p in (t.get("period_mm") or []) if p]
        if per:
            p = float(np.median(per))
            nm_, std = min(TILES_MM.items(), key=lambda kv: abs(np.log(kv[1] / p)))
            cues["tile"] = {"period_mm": round(p), "nearest": nm_, "scale_factor": round(std / p, 2),
                            "trusted": bool(abs(np.log(std / p)) < 0.15)}
    facs = [v["scale_factor"] for k, v in cues.items() if isinstance(v, dict) and "scale_factor" in v and (k != "tile" or v["trusted"])]
    lvl = "ok"
    if facs and max(abs(f - 1) for f in facs) > 0.25:
        lvl = "warn"
    add("C", lvl, "比例尺線索：" + "；".join(
        f"{k} ×{v['scale_factor']}" for k, v in cues.items() if isinstance(v, dict) and "scale_factor" in v) + ("" if lvl == "ok" else " (相差 > 25 %)"), **cues)
    # D / E
    if os.path.exists(mp):
        J = jload(mp)
        bad = [t["mean"]["hex"] for md in J["modules"] for t in md["materials"]
               if t["mean"]["munsell"].startswith("N") and t["mean"]["chroma"] > 8]
        if bad:
            add("D", "warn", f"Munsell 中性但彩度 > 8：{', '.join(bad)}")
        dark = [e for e in J["elements"] for c in (e.get("main") or [])[:1] if c["lab"][0] < 20]
        add("E", "info", f"元素主色 L* < 20 (陰影 / 玻璃反射) {len(dark)} 個：只列「暗部」，不進指引色票", n=len(dark))
        thin = [md["role"] for md in J["modules"] if md.get("wall_share", 1) < 0.10]
        if thin:
            add("H", "warn", f"牆面可見 < 10 %：{', '.join(thin)}（色票從同棟其他模組借）", modules=thin)
    # F / G
    st2 = jload(os.path.join(bdir2(key), "stack.json"))
    ident = st2.get("same_as") or key
    night = "夜" in ANN.get(photo, {}).get("light", "")
    if st2.get("same_as"):
        add("F", "info", f"與 {st2['same_as']} 同棟：統計只算一次", same_as=st2["same_as"])
    if night:
        add("G", "warn", "夜拍：幾何可用，色票不列入")
    # I
    Ms = next((e for e in B["stack"] if e["role"] == "M" and e.get("group")), None)
    nfl = (Ms["n"] * len(Ms["group"])) if Ms else 0
    if Ms and Ms["n"] == 1 and nfl >= 3:
        add("I", "warn", f"{nfl} 個中層找不到重複週期 (每層各自一型)")
    level = "fail" if any(c["level"] == "fail" for c in out) else "warn" if any(c["level"] == "warn" for c in out) else "ok"
    return {"items": out, "exclude_modules": excl, "identity": ident, "night": night, "level": level}


def main():
    keys = sys.argv[1:] or sorted(os.path.relpath(os.path.dirname(p), OUT4).replace(os.sep, "/")
                                  for p in glob.glob(os.path.join(OUT4, "*", "*", "building.json")))
    for k in keys:
        p = os.path.join(OUT4, *k.split("/"), "building.json")
        B = jload(p)
        B["checks"] = check(k, B, os.path.dirname(p))
        jdump(B, p)
        print(k, B["checks"]["level"], [f"{c['code']}:{c['level']}" for c in B["checks"]["items"] if c["level"] != "info"], flush=True)
    # K: duplicate photos
    files = sorted(glob.glob(os.path.join(SRC, "*")))
    h = {}
    for f in files:
        h.setdefault(hashlib.md5(open(f, "rb").read()).hexdigest(), []).append(os.path.basename(f))
    dup = [v for v in h.values() if len(v) > 1]
    copies = [os.path.basename(f) for f in files if "複製" in f]
    jdump({"duplicate_groups": dup, "copy_named": copies,
           "note": "「- 複製」檔沒有與其他照片位元組相同 → 只是檔名問題" if not dup else "有位元組相同的照片"},
          os.path.join(os.path.dirname(OUT4), "checks_global.json"))
    print("K duplicates", dup, "copy-named", copies)


if __name__ == "__main__":
    main()
