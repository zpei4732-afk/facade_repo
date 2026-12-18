"""
v5 step 8b (note v5 section 4.3.4): provisional material names for the samples.
Zero-shot CLIP (local openai/clip-vit-base-patch32, already in the HF cache) until the user has named 30-50 samples;
then names come from nearest neighbours of those labels (DINOv2-small, also cached) - see label file
v5/material_labels.json ({"<key>|<module>|<k>": "二丁掛"}).
Run with ComfyUI's python:  python_embeded\\python.exe clipname5.py [keys...]
"""
import os, sys, json, glob
import sys as _s; _s.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import repo_config as cfg  # noqa: E402
import numpy as np, torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
OUT5 = os.path.join(HERE, "out")
CLASSES = {
    "二丁掛": "a building wall covered with rectangular glazed ceramic tiles, brick-like, about 6 by 23 cm",
    "小口磚": "a building wall covered with small rectangular brick-face tiles",
    "馬賽克": "a building wall covered with tiny square mosaic tiles",
    "洗石子": "a wall of exposed aggregate washed pebble plaster, granular texture",
    "磨石子": "a polished terrazzo surface with stone chips",
    "水泥漆": "a smooth painted concrete or plaster wall",
    "石材": "a wall clad in large stone slabs",
    "鐵皮": "corrugated metal sheet cladding",
    "鋁板": "smooth aluminium composite panel cladding",
    "清水磚": "a red brick wall with mortar joints",
}
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = cfg.load_pretrained(CLIPModel, "openai/clip-vit-base-patch32").to(dev).eval()
proc = cfg.load_pretrained(CLIPProcessor, "openai/clip-vit-base-patch32")
names = list(CLASSES)


def feat(o, kind):
    """transformers >= 5 returns an output object instead of the projected tensor"""
    if torch.is_tensor(o):
        return o
    for a in (f"{kind}_embeds", "pooler_output"):
        v = getattr(o, a, None)
        if v is not None:
            proj = model.text_projection if kind == "text" else model.visual_projection
            if a == "pooler_output" and v.shape[-1] == proj.in_features and proj.in_features != proj.out_features:
                v = proj(v)
            return v
    raise TypeError(type(o))


with torch.no_grad():
    t = proc(text=[CLASSES[n] for n in names], return_tensors="pt", padding=True).to(dev)
    tf = feat(model.get_text_features(**t), "text"); tf = tf / tf.norm(dim=-1, keepdim=True)
keys = sorted(os.path.relpath(os.path.dirname(p), OUT5).replace(os.sep, "/") for p in glob.glob(os.path.join(OUT5, "*", "*", "materials.json")))
lp = os.path.join(HERE, "material_labels.json")
LABELS = json.load(open(lp, encoding="utf-8")) if os.path.exists(lp) else {}
feats = {}
for k in keys:                                   # image features of every sample (needed for nearest neighbours)
    J = json.load(open(os.path.join(OUT5, *k.split("/"), "materials.json"), encoding="utf-8"))
    for md in J["modules"]:
        for i, t in enumerate(md["materials"]):
            s = t.get("sample")
            if not s:
                continue
            im = Image.open(os.path.join(OUT5, *k.split("/"), s["file"])).convert("RGB")
            with torch.no_grad():
                x = proc(images=im, return_tensors="pt").to(dev)
                f = feat(model.get_image_features(**x), "image"); f = f / f.norm(dim=-1, keepdim=True)
            feats[f"{k}|{md['role']}|{i}"] = f[0]
lab_ids = [i for i in LABELS if i in feats]
use_knn = len(lab_ids) >= 30
if use_knn:
    LF = torch.stack([feats[i] for i in lab_ids])
for k in keys:
    p = os.path.join(OUT5, *k.split("/"), "materials.json")
    J = json.load(open(p, encoding="utf-8"))
    for md in J["modules"]:
        for i, t in enumerate(md["materials"]):
            sid = f"{k}|{md['role']}|{i}"
            if sid not in feats:
                continue
            if sid in LABELS:
                t["name"] = {"zh": LABELS[sid], "p": 1.0, "method": "人工標註"}
                continue
            f = feats[sid][None]
            if use_knn:
                sim = (f @ LF.T)[0]
                top = torch.topk(sim, min(3, len(lab_ids))).indices.tolist()
                votes = {}
                for j in top:
                    votes[LABELS[lab_ids[j]]] = votes.get(LABELS[lab_ids[j]], 0) + 1
                nm = max(votes, key=votes.get)
                t["name"] = {"zh": nm, "p": round(votes[nm] / len(top), 2), "method": f"最近鄰 (人工標註 {len(lab_ids)} 個)"}
                continue
            with torch.no_grad():
                pr = (100 * f @ tf.T).softmax(-1)[0].cpu().numpy()
            o = np.argsort(-pr)
            t["name"] = {"zh": names[o[0]], "p": round(float(pr[o[0]]), 2), "alt": names[o[1]], "method": "CLIP zero-shot (暫定，待人工標註)"}
    json.dump(J, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(len(feats), "samples;", len(lab_ids), "labelled;", "nearest neighbours" if use_knn else "zero-shot for the rest", flush=True)
