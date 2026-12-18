"""Add second faces of corner buildings to the annotation batches (in place, idempotent)."""
import os, json, glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACES = {
    # photo: (main id, new quad for main or None, side id, side, side quad, curved)
    "IMG_0255": ("B1", [[492, 135], [660, 130], [718, 690], [508, 690]], "B1s", "left", [[458, 140], [492, 135], [508, 690], [468, 690]], False),
    "IMG_0761": ("B1", None, "B1s", "left", [[140, 355], [330, 92], [318, 750], [68, 750]], True),
    "IMG_0763": ("B1", None, "B1s", "left", [[88, 95], [265, 0], [262, 572], [62, 562]], False),
    "IMG_0815": ("B1", None, "B1s", "left", [[122, 255], [208, 250], [205, 690], [95, 690]], False),
    "IMG_1126 - 複製": ("B1", None, "B1s", "right", [[282, 168], [400, 195], [422, 645], [318, 615]], False),
    "IMG_1127 - 複製": ("B1", None, "B1s", "left", [[192, 172], [338, 118], [345, 790], [168, 800]], False),
    "IMG_0933": ("B2", None, "B2s", "left", [[482, 150], [578, 120], [580, 545], [485, 545]], False),
    "IMG_0942": ("B1", None, "B1s", "right", [[545, 70], [760, 135], [765, 650], [545, 640]], True),
}
for f in sorted(glob.glob(os.path.join(ROOT, "annotations", "batch*.json"))):
    A = json.load(open(f, encoding="utf-8"))
    changed = False
    for photo, info in A.items():
        if photo == "IMG_0773":
            for b in info["buildings"]:
                if b["id"] == "B2" and b.get("corner_of") != "B1":
                    b["corner_of"], b["side"] = "B1", "left"; changed = True
        if photo not in FACES:
            continue
        mid, mquad, sid, side, squad, curved = FACES[photo]
        main = next(b for b in info["buildings"] if b["id"] == mid)
        if mquad and main["quad"] != mquad:
            main["quad"] = mquad; changed = True
        if not any(b["id"] == sid for b in info["buildings"]):
            info["buildings"].append({"id": sid, "name": main["name"] + f" ({'左' if side == 'left' else '右'}側面)",
                                      "floors": main.get("floors"), "quad": squad, "zones": {}, "signs": [], "mat": {},
                                      "corner_of": mid, "side": side, "curved_corner": curved, "note": "轉角第二立面"})
            changed = True
    if changed:
        json.dump(A, open(f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("patched", os.path.basename(f))
