"""
v5 pipeline runner (note v5 section 9). Needs rect_wide / wide_depth / wide_inst for the keys (wide5.py,
depth_wide5.py and sam_wide5.py, the last two with ComfyUI's python).

  python run5.py [keys...]           per facade: stage -> (corner side face: shared slabs) -> analyse -> depth levels
                                     -> clean -> textures -> materials -> samples -> checks -> elevations
  python run5.py --post              library, Blender GN rebuild + glTF, score, CLIP names, corner eval, report
Main faces run before their corner side faces (the side face takes the main face's slabs).
"""
import os, sys, subprocess, time
os.environ["FACADE_V5"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
V4 = os.path.join(os.path.dirname(HERE), "v4")
sys.path.insert(0, V4); sys.path.insert(0, HERE)
from common4 import *          # noqa
HERE = os.path.dirname(os.path.abspath(__file__))   # common4 exports its own HERE (v4)

import sys as _s; _s.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import repo_config as cfg  # noqa: E402
COMFY_PY = cfg.GPU_PYTHON
BLENDER = cfg.BLENDER
ENV = dict(os.environ, FACADE_V5="1", PYTHONIOENCODING="utf-8",
           BLENDER_USER_RESOURCES=os.path.join(ROOT, "v2", ".blender_user"))   # never touch the user's Blender profile


FAILED = []   # steps that crashed; the run ends with a non-zero exit code if any


def sh(args, cwd=HERE, timeout=3600):
    t = time.time()
    r = subprocess.run(args, cwd=cwd, env=ENV, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    out = (r.stdout or "") + (r.stderr or "")
    tail = "\n".join(l for l in out.splitlines() if l.strip() and "Warning" not in l)[-1500:]
    print(f"$ {' '.join(os.path.basename(a) for a in args[:3])} ... ({time.time() - t:.0f}s, rc={r.returncode})\n{tail}\n", flush=True)
    if r.returncode or "Traceback (most recent call last)" in out:
        FAILED.append(" ".join(os.path.basename(a) for a in args[1:4]))
    return r.returncode


def per_key(keys):
    import corner5
    mains = [k for k in keys if not jload(os.path.join(ROOT, "v2", "out", *k.split("/"), "facade.json")).get("corner")]
    sides = [k for k in keys if k not in mains]
    for group in (mains, sides):
        if not group:
            continue
        sh([sys.executable, "stage5.py", *group])
        for k in group:
            if k in sides:
                print(k, "shared slabs:", corner5.share(k), flush=True)
        sh([sys.executable, os.path.join(V4, "analyze4.py"), *group], cwd=V4)
        for s in ("levels5.py", "clean5.py"):
            sh([sys.executable, s, *group])
        sh([sys.executable, os.path.join(V4, "textures4.py"), *group], cwd=V4)
        sh([sys.executable, os.path.join(V4, "materials4.py"), *group], cwd=V4)
        for s in ("samples5.py", "checks5.py", "elev5.py"):
            sh([sys.executable, s, *group])


def post():
    sh([sys.executable, os.path.join(V4, "library.py")], cwd=V4)
    if BLENDER:
        sh([BLENDER, "-b", "--python", os.path.join(V4, "gn_build.py")], cwd=V4, timeout=5400)
    else:
        print("BLENDER not set in config.local.json: skipped gn_build (no 3D rebuild)")
    sh([sys.executable, "score5.py"])
    sh([COMFY_PY, "clipname5.py"])
    sh([sys.executable, "corner5.py", "detect"])
    sh([sys.executable, "elev5.py"])
    sh([sys.executable, "report5.py"])


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--post"]:
        post()
    else:
        per_key(a or M5)
    if FAILED:
        print(f"{len(FAILED)} step(s) FAILED:", "; ".join(FAILED))
        sys.exit(1)
    print("all steps OK")
