"""
Materials + palettes on the v4 bands (B / M1.. / T / A from building.json bands_px), same method as v2 materials.py
(shadow-merged patch clustering, Munsell, body/joint, tile period, element colours).

  python materials4.py [keys...]    -> out/<photo>/<id>/materials.json + mat_<module>_<k>.png
"""
import os, sys, glob
import numpy as np, cv2
from PIL import Image
from common4 import *
import materials as M2          # v2/materials.py (guarded main)


def run(key):
    d2, d4 = bdir2(key), os.path.join(OUT4, *key.split("/"))
    B = jload(os.path.join(d4, "building.json"))
    img = np.asarray(Image.open(os.path.join(d2, "rect.jpg")).convert("RGB"))
    H, W = img.shape[:2]
    lab_img = rgb_to_lab(img.reshape(-1, 3)).reshape(H, W, 3)
    _, insts = load_instances(d2)
    valid = img.max(2) > 6
    cleaned = set()
    if os.path.exists(os.path.join(d4, "clean.jpg")):
        # v5: palettes from the clean facade; pixels filled by the inpainting model never count, copies do
        img = np.asarray(Image.open(os.path.join(d4, "clean.jpg")).convert("RGB"))
        lab_img = rgb_to_lab(img.reshape(-1, 3)).reshape(H, W, 3)
        valid &= read_gray(os.path.join(d4, "clean_src.png")) != 2
        cleaned = {"sign", "letters", "grille", "ac", "pipe", "awning", "railing", "shutter_box"} | OCCL
    dp = os.path.join(d2, "depth_rect.npz")
    if os.path.exists(dp):                       # sky / far background from Depth Pro
        Zr = cv2.resize(np.load(dp)["depth"].astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
        ok = valid & np.isfinite(Zr)
        if ok.any():
            valid &= ~(np.isfinite(Zr) & (Zr > 1.5 * np.nanmedian(Zr[ok])))
    elem = np.zeros((H, W), bool); elem_a = np.zeros((H, W), bool)
    for ins in insts:
        if ELEM.get(ins["cls"], {}).get("kind") == "relief" or ins["cls"] in ("column", "frame", "block") or ins["cls"] in cleaned:
            continue                              # wall relief is made of wall material
        pm = paste(ins, W, H)
        elem |= pm
        if ins["cls"] not in ("roof_add", "shutter", "awning", "window"):
            elem_a |= pm
    dil = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    wall = valid & ~dil(elem) & (lab_img[..., 0] > 15)
    wall_a = valid & ~dil(elem_a) & (lab_img[..., 0] > 15)     # inside a roof addition its sheet IS the cladding
    ppm = B["px_per_m"]
    bands = [b for b in B["bands_px"] if b.get("module")]
    names = []
    for b in bands:
        if b["module"] not in names:
            names.append(b["module"])
    mods = []
    for nm in names:
        rows = np.zeros(H, bool)
        for b in bands:
            if b["module"] == nm:
                rows[b["y0"]:b["y1"]] = True
        wm = (wall_a if nm == "A" else wall) & rows[:, None]
        mats = M2.module_materials(img, lab_img, wm, ppm, nm, d4)
        mods.append({"role": nm, "bands": sum(1 for b in bands if b["module"] == nm),
                     "wall_share": round(float(wm.sum() / max(1, rows.sum() * W)), 3), "materials": mats})

    def owner_of(yc):
        for b in B["bands_px"]:
            if b["y0"] <= yc < b["y1"]:
                return b.get("module") or b["role"]
        return "?"
    ec = M2.element_colours(img, lab_img, insts, W, H, owner_of)
    res = {"id": key, "modules": mods, "elements": ec}
    jdump(res, os.path.join(d4, "materials.json"))
    return res


def main():
    keys = sys.argv[1:] or sorted(os.path.relpath(os.path.dirname(p), OUT4).replace(os.sep, "/")
                                  for p in glob.glob(os.path.join(OUT4, "*", "*", "building.json")))
    for k in keys:
        try:
            r = run(k)
            print(k, [(m["role"], len(m["materials"])) for m in r["modules"]], len(r["elements"]), "elem", flush=True)
        except Exception as ex:
            import traceback; traceback.print_exc(); print("FAILED", k, ex)


if __name__ == "__main__":
    main()
