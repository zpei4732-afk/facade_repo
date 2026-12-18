"""Everything that differs between computers lives here.

Priority: environment variable FACADE_<NAME>  >  config.local.json  >  default below.
Copy config.example.json to config.local.json and fill in your own paths (never commit it).
Relative paths are relative to the repository folder.
"""
import json
import os
import shutil
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
_path = os.path.join(REPO, "config.local.json")
_local = json.load(open(_path, encoding="utf-8-sig")) if os.path.exists(_path) else {}


def _get(name, default=""):
    return os.environ.get("FACADE_" + name) or _local.get(name) or default


def _abs(p):
    return p if not p or os.path.isabs(p) else os.path.normpath(os.path.join(REPO, p))


def _first_existing(paths):
    return next((p for p in paths if os.path.exists(p)), "")


PHOTOS = _abs(_get("PHOTOS", "photos"))
# folder that contains ComfyUI's main.py (only needed for the two SAM 3.1 scripts)
COMFY_ROOT = _abs(_get("COMFY_ROOT"))
# python with torch + transformers (+ ComfyUI's requirements for SAM)
GPU_PYTHON = _get("GPU_PYTHON", sys.executable)
# Blender 4.5 executable (only needed for the Geometry Nodes rebuild / glTF export)
BLENDER = _get("BLENDER", shutil.which("blender") or "")
# a font with Chinese glyphs for the QA overlays
FONT = _get("FONT", _first_existing([r"C:\Windows\Fonts\msjh.ttc",
                                     "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                                     "/System/Library/Fonts/PingFang.ttc"]))


def load_pretrained(cls, repo, **kw):
    """from_pretrained from the local cache without touching the network; download only if it is not there"""
    try:
        return cls.from_pretrained(repo, local_files_only=True, **kw)
    except OSError:
        print("downloading", repo, flush=True)
        return cls.from_pretrained(repo, **kw)


def require(name):
    v = globals().get(name)
    if not v:
        raise SystemExit(f"{name} is not set. Add it to config.local.json (see config.example.json) "
                         f"or set the environment variable FACADE_{name}.")
    return v
