"""Aggregate v2 outputs -> CSVs, GIMP palettes, dataset statistics, index.html (in v2/out)."""
import os, json, csv, math, html, glob
import numpy as np
from sklearn.cluster import KMeans
from common import *
from materials import munsell, colour_entry, de00

E = html.escape
ALL = os.path.join(OUT, "_all")
os.makedirs(ALL, exist_ok=True)
ANN = {}
for f in sorted(glob.glob(os.path.join(ROOT, "annotations", "batch*.json"))):
    ANN.update(json.load(open(f, encoding="utf-8")))
ROLE_ZH = {"base": "底層/一樓", "typical": "中層重複單元", "top": "頂部/女兒牆", "roof_add": "頂加", "lower": "中段(M)",
           "middle": "中段(M)", "upper": "上段特殊層", "fence": "圍牆/大門"}
CLS_ZH = {"glass": "玻璃", "frame_alu": "窗框(鋁)", "grille": "鐵窗", "shutter": "鐵捲門", "door": "門",
          "storefront": "店面", "awning": "雨遮", "ac": "冷氣", "sign": "招牌", "letters": "立體字", "railing": "欄杆",
          "column": "壁柱", "block": "裝飾塊", "slot": "通風孔", "frame": "窗框飾", "pipe": "管線", "roof_add": "頂加鐵皮",
          "window": "窗", "arch": "拱窗", "pilaster": "壁柱", "fin": "鰭板", "ledge": "水平飾帶", "balcony_wall": "陽台欄板",
          "planter": "花台", "canopy": "窗簷", "band": "水平帶(材質)", "pier": "直向柱帶(材質)", "panel": "面材分區",
          "fence": "圍牆", "gate": "大門", "pier_gate": "門柱", "shutter_box": "鐵捲門捲箱", "shutter_rail": "鐵捲門側柱",
          "recess": "凹入(深度)"}
GROUP = {"shutter_rail": "shutter", "shutter_box": "shutter", "gate": "fence", "pier_gate": "fence"}

B = []
for photo, bid, d in building_dirs():
    try:
        fac = json.load(open(os.path.join(d, "facade.json"), encoding="utf-8"))
        mat = json.load(open(os.path.join(d, "materials.json"), encoding="utf-8"))
        st = json.load(open(os.path.join(d, "stack.json"), encoding="utf-8"))
        rj = json.load(open(os.path.join(d, "rect.json"), encoding="utf-8"))
    except FileNotFoundError:
        continue
    light = ANN.get(photo, {}).get("light", "")
    name = next((b["name"] for b in ANN.get(photo, {}).get("buildings", []) if b["id"] == bid), "")
    B.append({"photo": photo, "id": bid, "dir": d, "fac": fac, "mat": mat, "st": st, "rect": rj, "light": light, "name": name,
              "night": "夜" in light})


def rel(d, f):
    return os.path.relpath(os.path.join(d, f), OUT).replace("\\", "/")


def role_of(m):
    r = m["role"]
    return "lower" if r.startswith("floor_") else r


# ---------------- CSVs ----------------
with open(os.path.join(ALL, "modules.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["photo", "building", "name", "role", "repeat", "height_m", "width_m", "n_elements", "opening_ratio", "has_grille", "has_shutter"])
    for b in B:
        mods = b["fac"]["stack"] + ([b["fac"]["roof_add"]] if b["fac"]["roof_add"] else [])
        for m in mods:
            A = b["fac"]["facade_width"] * m["height"]
            op = sum(e["w"] * e["h"] for e in m["elements"] if ELEM.get(e["cls"], {}).get("kind") == "opening" or e["cls"] == "grille")
            w.writerow([b["photo"], b["id"], b["name"], m["role"], m.get("repeat", 1), m["height"], b["fac"]["facade_width"],
                        len(m["elements"]), round(min(1, op / A), 3) if A else "", any(e["cls"] == "grille" for e in m["elements"]),
                        any(e["cls"] == "shutter" for e in m["elements"])])
with open(os.path.join(ALL, "materials.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["photo", "building", "role", "k", "share", "mean_hex", "munsell", "L", "a", "b", "chroma", "body_hex", "joint_hex",
                "period_x_mm", "period_y_mm", "sigmaL", "night"])
    for b in B:
        for m in b["mat"]["modules"]:
            for k, t in enumerate(m["materials"]):
                bj = t["body_joint"] + [{}, {}]
                w.writerow([b["photo"], b["id"], m["role"], k, t["share"], t["mean"]["hex"], t["mean"]["munsell"], *t["mean"]["lab"],
                            t["mean"]["chroma"], bj[0].get("hex"), bj[1].get("hex"), *t["period_mm"], t["texture_sigmaL"], b["night"]])
with open(os.path.join(ALL, "elements.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["photo", "building", "class", "class_zh", "module", "score", "main_hex", "main_munsell", "main_share", "second_hex", "night"])
    for b in B:
        for e in b["mat"]["elements"]:
            m0 = e["main"][0]; m1 = e["main"][1] if len(e["main"]) > 1 else {}
            w.writerow([b["photo"], b["id"], e["cls"], CLS_ZH.get(e["cls"], e["cls"]), e["module"], e["score"], m0["hex"], m0["munsell"],
                        m0.get("share"), m1.get("hex", ""), b["night"]])


def gpl(path, name, cols):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"GIMP Palette\nName: {name}\nColumns: 8\n#\n")
        for c in cols:
            r, g, bb = (int(c["hex"][i:i + 2], 16) for i in (1, 3, 5))
            f.write(f"{r:3d} {g:3d} {bb:3d}\t{c['hex']} {c.get('munsell', '')} n={c.get('n', '')}\n")


def master(labs, wts, owners, k_max=10):
    labs, wts = np.asarray(labs), np.asarray(wts)
    if len(labs) < 3:
        return []
    k = int(min(k_max, max(2, len(labs) // 4)))
    km = KMeans(n_clusters=k, n_init=8, random_state=0).fit(labs, sample_weight=wts)
    out = []
    for c in range(k):
        idx = np.where(km.labels_ == c)[0]
        if not len(idx):
            continue
        e = colour_entry(km.cluster_centers_[c])
        e["n"] = len(set(owners[i] for i in idx)); e["weight"] = round(float(wts[idx].sum()), 2)
        out.append(e)
    return sorted(out, key=lambda e: -e["weight"])


# ---------------- master palettes ----------------
MAT_MASTER = {}
for role in ("base", "lower", "typical", "upper", "top", "roof_add"):
    labs, wts, own = [], [], []
    for b in B:
        if b["night"]:
            continue
        for m in b["mat"]["modules"]:
            r = "lower" if m["role"].startswith("floor_") else m["role"]
            if r != role:
                continue
            for t in m["materials"]:
                labs.append(t["mean"]["lab"]); wts.append(t["share"]); own.append(b["photo"] + b["id"])
    MAT_MASTER[role] = master(labs, wts, own)
    if MAT_MASTER[role]:
        gpl(os.path.join(ALL, f"material_{role}.gpl"), f"TW facade material - {role}", MAT_MASTER[role])
EL_MASTER = {}
INST_CLS = ("grille", "glass", "frame_alu", "sign", "roof_add")          # pixel-precise instance colours
VEC_CLS = ("shutter", "door", "storefront", "window", "arch", "awning", "railing", "ac", "balcony_wall", "ledge", "fin",
           "pilaster", "planter", "canopy", "block", "band", "pier", "fence")  # vector-element colours (groups merged)
for cls in INST_CLS + VEC_CLS:
    labs, wts, own = [], [], []
    for b in B:
        if b["night"]:
            continue
        src = b["mat"]["elements"] if cls in INST_CLS else b["mat"].get("vector_elements", [])
        for e in src:
            if GROUP.get(e["cls"], e["cls"]) == cls:
                labs.append(e["main"][0]["lab"]); wts.append(1.0); own.append(b["photo"] + b["id"])
    EL_MASTER[cls] = master(labs, wts, own, k_max=8)
    if EL_MASTER[cls]:
        gpl(os.path.join(ALL, f"element_{cls}.gpl"), f"TW facade element - {cls}", EL_MASTER[cls])
jdump({"materials": MAT_MASTER, "elements": EL_MASTER}, os.path.join(ALL, "master_palettes.json"))

# ---------------- grammar stats ----------------
reps = [next((m["repeat"] for m in b["fac"]["stack"] if m["role"] == "typical"), 0) for b in B]
roof_n = sum(1 for b in B if b["fac"]["roof_add"])
grille_n = sum(1 for b in B if any(e["cls"] == "grille" for m in b["fac"]["stack"] for e in m["elements"]))
shutter_base = sum(1 for b in B if any(e["cls"] == "shutter" for m in b["fac"]["stack"] if m["role"] == "base" for e in m["elements"]))
ceval = json.load(open(os.path.join(OUT, "_color_eval.json"), encoding="utf-8")) if os.path.exists(os.path.join(OUT, "_color_eval.json")) else {}


# ---------------- HTML ----------------
def chip(c, big=False, extra=""):
    tip = f'{c["hex"]} · {c.get("munsell", "")}{extra}'
    return (f'<span class="chip{" big" if big else ""}" title="{E(tip)}"><i style="background:{c["hex"]}"></i>'
            f'<b>{c["hex"]}</b><em>{E(c.get("munsell", ""))}</em>{E(extra)}</span>')


def master_row(title, cols):
    if not cols:
        return ""
    return (f'<div class="mrow"><h4>{E(title)}</h4><div class="mchips">' + "".join(
        f'<div class="mc"><i style="background:{c["hex"]}"></i><b>{c["hex"]}</b><span>{E(c["munsell"])}</span><span class="mu">{c["n"]} 棟</span></div>'
        for c in cols) + "</div></div>")


cards = []
for b in B:
    d = b["dir"]; fac = b["fac"]
    rows = []
    allm = fac["stack"] + ([fac["roof_add"]] if fac["roof_add"] else [])
    mats_by_role = {}
    for m in b["mat"]["modules"]:
        mats_by_role.setdefault(m["role"], m)
    for m in allm:
        mm = mats_by_role.get(m["role"]) or mats_by_role.get(role_of(m))
        mat_html = ""
        if mm:
            for t in mm["materials"]:
                per = [p for p in t["period_mm"] if p]
                mat_html += (f'<div class="mat"><img src="{rel(d, t["swatch"])}" loading="lazy" alt="">'
                             f'<div>{chip(t["mean"], True, f" {t["share"]*100:.0f}%")}<div class="bj">本體/縫 '
                             + "".join(chip(x) for x in t["body_joint"][:2])
                             + (f' · 週期≈{"×".join(str(p) for p in per)}mm' if per else "")
                             + (f' · 陰影已排除 {t["shadow_share"]*100:.0f}%' if t.get("shadow_share", 0) > 0.02 else "")
                             + "</div></div></div>")
        els = {}
        for e in m["elements"]:
            els[e["cls"]] = els.get(e["cls"], 0) + 1
        el_txt = "、".join(f"{CLS_ZH.get(k, k)}×{v}" for k, v in els.items()) or "—"
        rows.append(f'<tr><td class="role r-{m["role"].split("_")[0]}">{E(ROLE_ZH.get(role_of(m), m["role"]))}'
                    f'{" ×" + str(m.get("repeat", 1)) if m.get("repeat", 1) > 1 else ""}</td><td>{m["height"]:.2f} m</td>'
                    f'<td class="els">{E(el_txt)}</td><td>{mat_html or "<span class=mu>(牆面幾乎被元素覆蓋)</span>"}</td></tr>')
    ec = {}
    for e in b["mat"]["elements"]:
        if e["cls"] in INST_CLS:
            ec.setdefault(e["cls"], []).append(e["main"][0])
    for e in b["mat"].get("vector_elements", []):
        g = GROUP.get(e["cls"], e["cls"])
        if g in VEC_CLS:
            ec.setdefault(g, []).append(e["main"][0])
    ec_html = "".join(f'<div class="ec"><span class="ecl">{E(CLS_ZH.get(k, k))}</span>' + "".join(chip(c) for c in v[:4]) + "</div>"
                      for k, v in ec.items() if k not in ("letters", "pipe"))
    flags = ""
    if b["night"]: flags += '<span class="flag warn">夜拍·色彩不可靠</span>'
    if "fallback" in b["rect"]["vp_source"]: flags += '<span class="flag">透視校正: 四點備援</span>'
    if b["st"]["method"] in ("override", "manual"): flags += '<span class="flag ok">分層已人工校正</span>'
    else: flags += '<span class="flag">分層: 自動(週期)</span>'
    if fac.get("same_as"): flags += f'<span class="flag">同棟: {E(fac["same_as"])}</span>'
    if fac.get("x_units", 1) > 1: flags += f'<span class="flag ok">橫向相同單元 ×{fac["x_units"]}</span>'
    nd = sum(1 for m in fac["stack"] for e in m["elements"] if e.get("depth_src") == "DepthPro")
    ne = sum(1 for m in fac["stack"] for e in m["elements"])
    flags += f'<span class="flag">深度實測元素 {nd}/{ne}</span>'
    if fac.get("corner"): flags += f'<span class="flag">轉角第二立面 ({ "左" if fac["corner"]["side"] == "left" else "右"}側) → {E(fac["corner"]["main"])}</span>'
    prev = [p for p in ("bl_front.png", "bl_34.png") if os.path.exists(os.path.join(d, p))]
    # side view: corner buildings use the real second elevation; others the depth-guess profile
    side_html = f'<figure><img src="{rel(d, "side.svg")}" loading="lazy" alt=""><figcaption>側面推測 (圖3)</figcaption></figure>'
    if fac.get("side_faces"):
        sides = [os.path.join(os.path.dirname(d), s) for s in fac["side_faces"]]
        side_html = "".join(f'<figure><img src="{rel(s, "elevation.svg")}" loading="lazy" alt=""><figcaption>轉角側立面 {os.path.basename(s)} (實際第二立面)</figcaption></figure>'
                            for s in sides if os.path.exists(os.path.join(s, "elevation.svg"))) + side_html
    cards.append(f'''<article class="card" id="{E(b["photo"])}-{b["id"]}"><header><h3>{E(b["photo"])} · {b["id"]} {E(b["name"])}</h3>
<div class="meta">立面寬 {fac["facade_width"]:.2f} m · 比例尺 {fac["px_per_m"]:.0f} px/m ({E(fac["scale_source"])}) · {E(b["light"])} {flags}</div></header>
<div class="figs"><figure><img src="{rel(d, "stack_overlay.jpg")}" loading="lazy" alt=""><figcaption>校正立面 + 分層</figcaption></figure>
<figure><img src="{rel(d, "elevation.svg")}" loading="lazy" alt=""><figcaption>正立面向量 (圖2)</figcaption></figure>
{side_html}
{f'<figure><img src="{rel(d, "depth_rect.jpg")}" loading="lazy" alt=""><figcaption>Depth Pro 深度(原圖推論→同一透視拉伸)</figcaption></figure>' if os.path.exists(os.path.join(d, "depth_rect.jpg")) else ""}
{f'<figure><img src="{rel(d, "relief.jpg")}" loading="lazy" alt=""><figcaption>凹凸 relief (紅凸/藍凹, ±0.6 m)</figcaption></figure>' if os.path.exists(os.path.join(d, "relief.jpg")) else ""}
{"".join(f'<figure><img src="{rel(d, p)}" loading="lazy" alt=""><figcaption>Geometry Nodes 堆疊</figcaption></figure>' for p in prev)}</div>
<table class="mods"><tr><th>模組</th><th>高</th><th>元素</th><th>材質(全部)</th></tr>{"".join(rows)}</table>
<div class="ecs"><h5>元素色</h5>{ec_html}</div></article>''')

ce_rows = "".join(f'<tr><td>{E(k)}</td><td>{v["mean_dE"]}</td><td>{v["median_dE"]}</td><td>{v["n"]}</td></tr>'
                  for k, v in sorted(ceval.items(), key=lambda kv: kv[1]["mean_dE"]))
mat_rows = "".join(master_row(ROLE_ZH[r], MAT_MASTER.get(r, [])) for r in ("base", "lower", "typical", "upper", "top", "roof_add"))
el_rows = "".join(master_row(CLS_ZH.get(c, c), v) for c, v in EL_MASTER.items())
rep_hist = {r: reps.count(r) for r in sorted(set(reps))}
page = f'''<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>台灣立面 v2 模組化</title><style>
:root{{--bg:#f5f3ee;--card:#fff;--ink:#1e1c19;--mu:#6d675e;--line:#e0dbd1;--acc:#3b3b8f}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151412;--card:#1d1b18;--ink:#ebe5d9;--mu:#a29b8f;--line:#35312b;--acc:#a9a9ff}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 "Noto Sans TC","Microsoft JhengHei",system-ui,sans-serif}}
main{{max-width:1400px;margin:0 auto;padding:22px 16px 80px}}h1{{font-size:25px;margin:0}}h2{{font-size:19px;margin:34px 0 10px;border-bottom:1px solid var(--line);padding-bottom:5px}}
h3{{font-size:16px;margin:0}}h4{{margin:0;font-size:14px}}h5{{margin:8px 0 4px;font-size:13px;color:var(--acc)}}.mu{{color:var(--mu)}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:16px 0}}.meta{{font-size:12px;color:var(--mu)}}
.figs{{display:flex;gap:10px;overflow-x:auto;margin:10px 0}}.figs figure{{margin:0;flex:none}}.figs img{{height:380px;border:1px solid var(--line);border-radius:6px;background:#fff}}
figcaption{{font-size:11px;color:var(--mu)}}table{{border-collapse:collapse;width:100%;font-size:12.5px}}td,th{{border-bottom:1px solid var(--line);padding:6px;text-align:left;vertical-align:top}}
.role{{white-space:nowrap;font-weight:600}}.r-base{{color:#c46a12}}.r-typical{{color:#1f7fc4}}.r-top{{color:#7a4fd0}}.r-roof{{color:#c03030}}.r-floor{{color:#2e8b57}}
.els{{max-width:220px;color:var(--mu)}}.mat{{display:flex;gap:8px;align-items:center;margin:3px 0}}.mat img{{width:54px;height:54px;object-fit:cover;image-rendering:pixelated;border-radius:4px;border:1px solid var(--line)}}
.bj{{font-size:11px;color:var(--mu)}}.chip{{display:inline-flex;align-items:center;gap:4px;font:11px ui-monospace,Consolas,monospace;border:1px solid var(--line);border-radius:4px;padding:1px 5px 1px 2px;margin:1px}}
.chip i{{width:15px;height:15px;border-radius:2px;border:1px solid #0002;display:inline-block}}.chip.big i{{width:22px;height:22px}}.chip em{{font-style:normal;color:var(--mu)}}
.ec{{display:flex;flex-wrap:wrap;align-items:center;gap:3px;margin:2px 0}}.ecl{{width:90px;font-size:12px}}
.mrow{{margin:10px 0}}.mchips{{display:flex;flex-wrap:wrap;gap:6px;margin-top:5px}}.mc{{width:92px;display:flex;flex-direction:column;font:11px/1.3 ui-monospace,Consolas,monospace}}
.mc i{{height:42px;border-radius:4px;border:1px solid var(--line);margin-bottom:2px;display:block}}
.flag{{font-size:11px;padding:1px 6px;border-radius:8px;background:var(--line);margin-left:4px}}.flag.warn{{background:#f3c9b4;color:#6b2a0d}}.flag.ok{{background:#cfe8d2;color:#1d5a27}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}}.stat{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px}}.stat b{{font-size:22px;display:block}}
ul.m li{{margin:3px 0}}
</style></head><body><main>
<h1>台灣在地建築立面 · v2 模組化(Geometry Nodes 堆疊)</h1>
<p class="mu">{len(B)} 棟。主排面 = 底層 + [特殊層] + 中層 ×n + [特殊層] + 頂部；頂加獨立模組、獨立統計。元素由 SAM 3.1 文字提示分割，材質逐一取樣。</p>
<div class="stats"><div class="stat"><b>{len(B)}</b>棟建物</div><div class="stat"><b>{roof_n}</b>棟有頂加</div>
<div class="stat"><b>{grille_n}</b>棟有鐵窗</div><div class="stat"><b>{shutter_base}</b>棟一樓鐵捲門</div>
<div class="stat"><b>{E(", ".join(f"×{k}:{v}" for k, v in rep_hist.items()))}</b>中層重複次數分布</div></div>
<h2>方法</h2><ul class="m">
<li>透視校正：EXIF 等效焦距 → 相機內參 K；LSD 線段求垂直/水平消失點 → 虛擬相機旋轉 H=K·R·K⁻¹，得到正確長寬比(正交誤差多在 1° 內)；失敗時以四點備援並標示。</li>
<li>元素：SAM 3.1 (ComfyUI 原生節點, RTX 3080) 以文字提示「window / metal window grille / rolling shutter door / glass door / air conditioner / shop signboard / awning / ventilation slot / decorative block / pillar / corrugated metal roof …」在方形切塊上偵測，跨塊去重。</li>
<li>分層：頂加(任何材質) / 頂部 / 中層×n(僅完全相同樓層) / M(不同樓層合併×1) / 底層 / 圍牆；低層店屋全部人工逐張以尺規校正(stack_overrides.json)，高層塔樓以週期法自動並標示。中層貼圖取各層逐像素中位數。</li>
<li>橫向相同單元(連棟、相同開間)只畫一個單元再複製(x_units.json)；轉角建物另立第二立面，側視圖即為實際第二立面。</li>
<li>深度：Apple Depth Pro 於「原始照片」(每張一個涵蓋所有建物的裁切, 使用 EXIF 焦距) 推論公制深度，再用與照片相同的 homography 拉伸到正立面；以牆面擬合(平面 / 三次曲面 / 1 m 局部面 取雜訊最小者)得到凹凸 relief。元素深度 = 元素內與周邊牆環的差，高於雜訊才採用，否則用類別預設值；鐵窗/欄杆等可透視元素一律用預設值。</li>
<li>比例尺：Depth Pro 的 x/y 公制比例一致(±10%)且牆面雜訊低時採用實測，否則以中層樓高 3.0 m 假設。</li>
<li>陰影：材質分群時，同色相、較暗且空間上成片的子群視為陰影，併回受光材質且不計入色票；混色磚的明暗變化(零散分佈)保留。</li>
<li>材質：每模組牆面(扣除所有元素)以 12px 塊的 L*/a*/b*/紋理特徵分群，ΔE00&lt;10 合併，佔比 ≥4% 都列出；附本體/縫色、磚縫週期、Munsell。</li>
<li>元素色：鐵窗只取細條像素(頂帽變換)；玻璃 = 窗內部扣除鐵窗條與框；鋁框 = 窗外緣環；鐵捲門、門、雨遮、冷氣、招牌各自取色。</li>
<li>Blender：<code>facades_all.blend</code>，每棟一個 <code>*_STACK</code> 物件掛 FacadeStack 節點群(Base/Lower/Typical×Repeat/Upper/Top/Roof Add + 各高度 + 頂加開關/退縮)。</li></ul>
<h2>無色卡色彩校正測試</h2><p class="mu">以同一棟在不同照片的材質色差(ΔE00, 越小越一致)比較光源估計法。</p>
<table style="max-width:520px"><tr><th>方法</th><th>平均 ΔE</th><th>中位 ΔE</th><th>n</th></tr>{ce_rows}</table>
<h2>材質色票 (依模組角色)</h2>{mat_rows}
<h2>元素類別色票 (鐵窗/鐵捲門/玻璃/鋁框…)</h2>{el_rows}
<h2>逐棟</h2>{"".join(cards)}
</main></body></html>'''
open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(page)
print("report", len(B), "buildings")
