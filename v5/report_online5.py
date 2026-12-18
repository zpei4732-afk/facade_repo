"""
Online (Claude artifact) bundle of the v5 report.

  python report_online5.py v1      -> v5/report_online/v1/  (index.html, data.json, a/<slug>/..., t/<slug>.jpg)

Reads the local report data (v5/report/data.json, written by report5.py) and copies every file the page uses,
shrunk for the web, into a NEW versioned folder; nothing that exists is changed. Paths in data.json become
relative to the bundle; each building gets an ASCII slug (the page routes on #b-<slug>) and each material sample
an id usable as a database path (mat/<sid>).
Limits kept in mind: one artifact version holds at most 511 files / 256 MB, one publish at most 256 files.
"""
import os, sys, re, json, shutil
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REP = os.path.join(HERE, "report")
TPL = os.path.join(HERE, "report_online_template.html")
MAX_H = 1100          # px, aligned panels
MAX_WIDE = 1000       # px, silhouette / corner QA images
SAMPLE = 420          # px, material samples


def clean_nan(o):
    """NaN / inf are not JSON: browsers refuse the whole file"""
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    if isinstance(o, dict):
        return {k: clean_nan(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean_nan(v) for v in o]
    return o


def glb_to_json(src, dst):
    import struct, base64
    b = open(src, "rb").read()
    magic, ver, length = struct.unpack_from("<4sII", b, 0)
    assert magic == b"glTF", src
    off, js, binc = 12, None, b""
    while off < length:
        clen, ctype = struct.unpack_from("<I4s", b, off)
        chunk = b[off + 8:off + 8 + clen]
        if ctype == b"JSON":
            js = json.loads(chunk.decode("utf-8"))
        elif ctype == b"BIN\x00":
            binc = chunk
        off += 8 + clen
    if js.get("buffers"):
        js["buffers"][0]["uri"] = "data:application/octet-stream;base64," + base64.b64encode(binc).decode("ascii")
        js["buffers"][0]["byteLength"] = len(binc)
    json.dump(js, open(dst, "w", encoding="utf-8"), separators=(",", ":"))


def slugify(s):
    return re.sub(r"-+", "-", re.sub(r"[^A-Za-z0-9]+", "-", s)).strip("-")


def main(ver):
    out = os.path.join(HERE, "report_online", ver)
    if os.path.exists(out):
        sys.exit(f"{out} exists: pick a new version name (outputs are never overwritten)")
    os.makedirs(out)
    D = json.load(open(os.path.join(REP, "data.json"), encoding="utf-8"))
    files = 0
    used = set()

    def src(p):
        return os.path.normpath(os.path.join(REP, p)) if p else None

    def put(p, dst_rel, kind):
        nonlocal files
        s = src(p)
        if not s or not os.path.exists(s):
            return None
        d = os.path.join(out, dst_rel)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        ext = os.path.splitext(s)[1].lower()
        if ext == ".glb":
            # artifacts do not serve .glb: the same glTF as JSON with its buffer embedded (three.js reads either)
            d = os.path.splitext(d)[0] + ".json"; dst_rel = os.path.splitext(dst_rel)[0] + ".json"
            glb_to_json(s, d)
        elif ext == ".svg":
            shutil.copyfile(s, d)
        else:
            im = Image.open(s)
            if kind == "levels":                       # flat colours: small PNG
                im = im.convert("RGB")
                im.thumbnail((10000, MAX_H), Image.NEAREST)
                im = im.quantize(colors=16, method=Image.Quantize.MEDIANCUT)
                d = os.path.splitext(d)[0] + ".png"; dst_rel = os.path.splitext(dst_rel)[0] + ".png"
                im.save(d, optimize=True)
            else:
                im = im.convert("RGB")
                lim = {"panel": (10000, MAX_H), "wide": (MAX_WIDE, MAX_WIDE), "sample": (SAMPLE, SAMPLE),
                       "thumb": (260, 340), "diff": (10000, MAX_H)}[kind]
                im.thumbnail(lim, Image.LANCZOS if kind != "diff" else Image.NEAREST)
                d = os.path.splitext(d)[0] + ".jpg"; dst_rel = os.path.splitext(dst_rel)[0] + ".jpg"
                im.save(d, quality=82 if kind != "diff" else 90, optimize=True)
        files += 1
        return dst_rel.replace(os.sep, "/")

    for r in D["items"]:
        sl = slugify(r["key"])
        while sl in used:
            sl += "x"
        used.add(sl)
        r["slug"] = sl
        I = r["img"]
        base = f"a/{sl}/"
        r["thumb"] = put(r["thumb"], f"t/{sl}.jpg", "thumb")
        # v4-only facades: thumbnail only (one publish holds at most 256 files; their old elevations are the
        # F-cluttered ones the v5 note replaced)
        new = {"orig": put(I.get("orig"), base + "orig.jpg", "panel")} if r["v5"] else {"orig": r["thumb"]}
        if r["v5"]:
            new.update({
                "clean": put(I.get("clean"), base + "clean.jpg", "panel"),
                "levels": put(I.get("levels"), base + "levels.png", "levels"),
                "overlay": put(I.get("overlay"), base + "overlay.svg", "panel"),
                "elev": put(I.get("elev"), base + "elevation.svg", "panel"),
                "elevType": put(I.get("elevType"), base + "elevation_type.svg", "panel"),
                "wide": put(I.get("wide"), base + "wide.jpg", "wide"),
                "corner": put(I.get("corner"), base + "corner.jpg", "wide"),
                "levelDiff": put(I.get("levelDiff"), base + "level_diff.png", "diff"),
                "glb": put(I.get("glb"), base + "model.glb", "panel"),
                "glbMeta": I.get("glbMeta"),
            })
            if not new["glb"]:
                new["gnFront"] = put(I.get("gnFront"), base + "gn_front.jpg", "panel")
            for m in r["modules"]:
                for t in m["materials"]:
                    t["sid"] = slugify(t.get("id", "")) or None
                    if t.get("sample"):
                        t["sample"] = put(t["sample"], base + f"s_{m['name']}_{t['sid'][-1:]}_{t['hex'][1:]}.jpg", "sample")
                    t.pop("tile", None)
                m["texture"] = None
        r["img"] = {k: v for k, v in new.items() if v}
    D["head"]["generated"] = D["head"]["generated"]
    D["head"]["version"] = f"v5 線上快照 {ver}"
    json.dump(clean_nan(D), open(os.path.join(out, "data.json"), "w", encoding="utf-8"), ensure_ascii=False,
              separators=(",", ":"), allow_nan=False)
    shutil.copyfile(TPL, os.path.join(out, "index.html"))
    total = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(out) for f in fs)
    print(f"{out}: {files + 2} files, {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v1")
