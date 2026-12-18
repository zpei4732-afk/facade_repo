"""
Type library + material-scheme library + statistics (doc v4 section 6).

  python library.py            -> uses every v4/out/**/building.json
Writes v4/library.json and updates each building.json with type ids (stack[].type / group types, material_scheme id).

Type granularity (doc section 10, item 1, recommendation adopted): a module is a NEW type when its role, number of
openings per unit, opening infill set or D-level set differs; otherwise it is a parameter variant of the same type.
"""
import os, glob, json, math
import numpy as np
from common4 import *

DE_SCHEME = 6.0   # two schemes are the same when every shared slot is within this ΔE (CIE76, Lab)
SLOTS = ["wall_B", "wall_M", "wall_T", "wall_A", "trim", "frame", "glass", "metal", "shutter", "awning", "sign", "ac"]


def hex2lab(h):
    return rgb_to_lab([[int(h[i:i + 2], 16) for i in (1, 3, 5)]])[0]


def lighten(h, d=8):
    lab = hex2lab(h); lab[0] = min(100, lab[0] + d)
    return hexc(lab_to_rgb(lab)[0])


def scheme_slots(raw):
    g = lambda *ks: next((raw[k] for k in ks if k in raw), None)
    wall_M = g("wall_typical", "wall_middle", "wall_top", "wall_base") or "#bdb6a8"
    s = {"wall_B": g("wall_base") or wall_M, "wall_M": wall_M, "wall_T": g("wall_top") or wall_M,
         "wall_A": g("wall_roof_add") or "#9aa3a8", "trim": g("wall2_typical", "wall2_middle") or lighten(wall_M, 10),
         "frame": g("frame") or "#c9cdd0", "glass": g("glass") or "#3d4a52", "metal": g("metal") or "#3a3a3a",
         "shutter": g("shutter") or "#9a9c9e", "awning": g("awning") or "#6f8f7a", "sign": "#d8d2c4", "ac": "#e6e6e3"}
    return s


def descriptor(role, m):
    ops = m["openings"]
    n_unit = len(ops)
    infill = sorted(set(o["infill"] for o in ops))
    dset = sorted(set(e["D"] for e in m["relief"]))
    shapes = sorted(set(o["shape"] for o in ops if o["shape"] != "rect"))
    return f"{role}|{n_unit}|{','.join(infill)}|{','.join(shapes)}|{','.join(dset)}"


def main():
    import sys
    files = sorted(glob.glob(os.path.join(OUT4, "*", "*", "building.json")))
    if "all" not in sys.argv[1:]:       # default: milestone set only (v4: M1; v5: M5)
        ms = M5 if os.environ.get("FACADE_V5") == "1" else M1
        files = [f for f in files if os.path.relpath(os.path.dirname(f), OUT4).replace(os.sep, "/") in ms]
    seen_ident = set()
    Bs = {}
    for f in files:
        B = jload(f)
        Bs[B["id"]] = (f, B)
    types = {}          # descriptor -> {id, role, members:[...], params}
    counters = {}
    schemes = []        # [{id, slots, members}]
    stats = {"floors_M": [], "floors_total": [], "bays": [], "bay_w": [], "width": [], "floor_h": [], "has_A": [],
             "has_T": [], "has_B": [], "F_per_unit": {}, "group_size": []}
    for key, (f, B) in sorted(Bs.items()):
        mods = B["modules"]
        local2type = {}
        chk = B.get("checks") or {}
        excl = set(chk.get("exclude_modules", []))
        if any(n.startswith("M") for n in excl):     # one M library per rebuild: the whole M group goes together
            excl |= {n for n in mods if n.startswith("M")}
        ident = chk.get("identity", key)
        first = ident not in seen_ident          # v5 note 7-F: one building counts once in the statistics
        seen_ident.add(ident)
        for nm, m in mods.items():
            role = nm[0]
            dsc = descriptor(role, m)
            if nm in excl:
                # v5 note 7-A: implausible height -> not a library type for statistics / random streets; kept as
                # an 'X' type so the original building can still be rebuilt with it
                dsc = "X|" + dsc
            if dsc not in types:
                ck = ("X" if dsc.startswith("X|") else "") + role
                counters[ck] = counters.get(ck, 0) + 1
                types[dsc] = {"id": f"{ck}_{counters[ck]:03d}", "role": role, "descriptor": dsc, "members": [],
                              "excluded": dsc.startswith("X|")}
            t = types[dsc]
            t["members"].append({"building": key, "module": nm, "w": m["w"], "h": m["h"], "unit_w": m["unit_w"],
                                 "bays": m["bays"], "samples": m["samples"],
                                 "openings": [[o["w"], o["h"], o["infill"], o["shape"]] for o in m["openings"]]})
            local2type[nm] = t["id"]
            # fixture densities per unit (statistics for F scattering)
            for fx in m["fixtures"]:
                stats["F_per_unit"].setdefault(f"{role}:{fx['type']}", []).append(fx["p"])
        # stack -> type ids
        for e in B["stack"]:
            if e.get("module"):
                e["type"] = local2type[e["module"]]
            if e.get("group"):
                e["group_types"] = [local2type[g] for g in e["group"]]
        # scheme
        sl = scheme_slots(B.get("material_scheme_raw") or B.get("material_scheme") or {})
        found = None
        for sc in schemes:
            if all(np.linalg.norm(hex2lab(sl[k]) - hex2lab(sc["slots"][k])) < DE_SCHEME for k in ("wall_B", "wall_M", "wall_T")):
                found = sc; break
        if found is None:
            found = {"id": f"MS_{len(schemes) + 1:03d}", "slots": sl, "members": []}
            schemes.append(found)
        found["members"].append(key)
        B["material_scheme_raw"] = B.get("material_scheme_raw") or B.get("material_scheme")
        B["material_scheme"] = found["id"]
        B["material_slots"] = sl
        # stats
        if not first:
            jdump(B, f)
            continue
        st = {e["role"]: e for e in B["stack"]}
        nM = st["M"]["n"] * len(st["M"]["group"]) if st.get("M", {}).get("group") else 0
        stats["floors_M"].append(nM)
        stats["floors_total"].append(nM + (st["B"]["state"] == "present") + (st["T"]["state"] == "present"))
        stats["bays"].append(B["bays"]["count"]); stats["bay_w"].append(B["bays"]["width_m"])
        stats["width"].append(max(m["w"] for m in mods.values()) if mods else None)
        if st.get("M", {}).get("floor_h_m"):
            stats["floor_h"].append(st["M"]["floor_h_m"])
        # B and T always exist (labelled convention); A: existence flag, None = cannot tell (not counted)
        if st["A"].get("exists") is not None:
            stats["has_A"].append(int(st["A"]["exists"]))
        for r in ("T", "B"):
            if st[r]["state"] != "absent":
                stats["has_" + r].append(int(st[r]["state"] == "present"))
        if st.get("M", {}).get("group"):
            stats["group_size"].append(len(st["M"]["group"]))
        jdump(B, f)

    def summ(v):
        v = [x for x in v if x is not None]
        if not v:
            return None
        return {"n": len(v), "mean": round(float(np.mean(v)), 3), "min": round(float(np.min(v)), 3),
                "max": round(float(np.max(v)), 3), "values": v}
    S = {k: summ(v) for k, v in stats.items() if k != "F_per_unit"}
    S["F_per_unit"] = {k: {"n": len(v), "p_mean": round(float(np.mean(v)), 2)} for k, v in stats["F_per_unit"].items()}
    S["p_A"] = round(float(np.mean(stats["has_A"])), 2) if stats["has_A"] else None
    S["p_T"] = round(float(np.mean(stats["has_T"])), 2) if stats["has_T"] else None
    S["scheme_x_type"] = {sc["id"]: sorted({e.get("type") or ",".join(e.get("group_types", [])) for k in sc["members"]
                                             for e in Bs[k][1]["stack"] if e.get("type") or e.get("group_types")}) for sc in schemes}
    lib = {"types": sorted(types.values(), key=lambda t: t["id"]), "schemes": schemes, "stats": S,
           "buildings": sorted(Bs), "note": "type = role + openings/unit + infill set + non-rect shapes + D-level set"}
    jdump(lib, os.path.join(os.path.dirname(OUT4), "library.json"))
    print(len(types), "module types:", ", ".join(f"{t['id']}({len(t['members'])})" for t in lib["types"]))
    print(len(schemes), "material schemes;", "p_A", S["p_A"], "p_T", S["p_T"], "floors", S["floors_total"] and S["floors_total"]["values"])


if __name__ == "__main__":
    main()
