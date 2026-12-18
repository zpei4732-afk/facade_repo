"""Says what this computer can run.   python check_env.py"""
import importlib.util
import os
import subprocess

import repo_config as cfg


def line(ok, what, note=""):
    print(f"[{'OK' if ok else '--'}] {what}" + (f"  {note}" if note else ""))


print("CPU steps (stage, analyse, clean, textures, materials, checks, elevations, report)")
for mod, pip in [("numpy", "numpy"), ("cv2", "opencv-python"), ("PIL", "pillow"), ("sklearn", "scikit-learn"), ("colour", "colour-science")]:
    ok = importlib.util.find_spec(mod) is not None
    line(ok, pip, "" if ok else f"pip install {pip}")
photos = len([f for f in os.listdir(cfg.PHOTOS) if f.lower().endswith((".jpg", ".jpeg", ".png"))]) if os.path.isdir(cfg.PHOTOS) else 0
line(photos > 0, "photos", f"{photos} in {cfg.PHOTOS}")

print("GPU steps (Depth Pro, SAM 3.1, CLIP names)")
code = "import torch, transformers; print(torch.cuda.is_available())"
try:
    r = subprocess.run([cfg.GPU_PYTHON, "-c", code], capture_output=True, text=True, timeout=120)
    line(r.returncode == 0 and "True" in r.stdout, "torch + transformers + CUDA", cfg.GPU_PYTHON)
except OSError as ex:
    line(False, "GPU_PYTHON", str(ex))
node = os.path.join(cfg.COMFY_ROOT, "comfy_extras", "nodes_sam3.py") if cfg.COMFY_ROOT else ""
line(bool(node) and os.path.exists(node), "ComfyUI with SAM 3 nodes", cfg.COMFY_ROOT or "COMFY_ROOT not set")
ck = os.path.join(cfg.COMFY_ROOT, "models", "checkpoints", "sam3.1_multiplex_fp16.safetensors") if cfg.COMFY_ROOT else ""
line(bool(ck) and os.path.exists(ck), "SAM 3.1 checkpoint", "ComfyUI/models/checkpoints/sam3.1_multiplex_fp16.safetensors")

print("3D rebuild")
line(bool(cfg.BLENDER) and os.path.exists(cfg.BLENDER), "Blender 4.5", cfg.BLENDER or "BLENDER not set")
