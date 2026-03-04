"""
export_yolo.py
Downloads YOLO11n weights and exports to a TensorRT-ready ONNX file.

Key choices:
  format  = 'onnx'   — target format
  dynamic = True     — dynamic batch axis (CRITICAL: without this, TRT profile
                        cannot vary batch size at runtime)
  nms     = False    — raw output [B, 84, 8400]; NMS handled in C++
                        (TRT cannot efficiently optimise the ONNX NMS op and
                        its variable-length output breaks static memory layout)
  opset   = 12       — safe sweet spot: all YOLO11 ops supported, TRT 10 happy
  imgsz   = 640      — standard COCO inference resolution (H=W fixed; only
                        batch is dynamic — avoids 2-D dynamic profile complexity)
  half    = False    — keep FP32 weights in ONNX; precision chosen at TRT build
  simplify= True     — run onnx-simplifier to fold constants & clean dead nodes
"""

import shutil
from pathlib import Path

from ultralytics import YOLO

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = Path(__file__).parent
PROJECT_DIR = SCRIPT_DIR.parent
MODELS_DIR  = PROJECT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

DST_ONNX = MODELS_DIR / "yolo11n.onnx"

# ── Load model (downloads yolo11n.pt on first run) ────────────────────────────
print("=" * 52)
print("  YOLO11n ONNX Export")
print("=" * 52)

model = YOLO("yolo11n.pt")   # cached in ~/.config/Ultralytics/ after first DL
print(f"[Export] Model loaded: YOLO11n")
print(f"[Export] Task        : {model.task}")

# ── Export ────────────────────────────────────────────────────────────────────
print("[Export] Exporting to ONNX (dynamic=True, nms=False, opset=12) ...")

exported = model.export(
    format   = "onnx",
    imgsz    = 640,       # fixed spatial size; only batch is dynamic
    dynamic  = True,      # << THE critical flag — makes batch dim symbolic
    nms      = False,     # raw [B, 84, 8400] tensor; C++ handles NMS
    opset    = 12,        # TRT 10 compatible; covers all YOLO11 operators
    half     = False,     # FP32 weights in ONNX; precision set at TRT build
    simplify = True,      # onnx-simplifier: fold constants, prune dead nodes
    verbose  = False,
)

exported = Path(exported)
print(f"[Export] Raw output  : {exported}")

# ── Move to models/ ───────────────────────────────────────────────────────────
shutil.copy2(exported, DST_ONNX)
print(f"[Export] Copied to   : {DST_ONNX}")

# ── Verify ────────────────────────────────────────────────────────────────────
import onnx

model_proto = onnx.load(str(DST_ONNX))
onnx.checker.check_model(model_proto)

graph   = model_proto.graph
inputs  = [(t.name, [d.dim_value if d.dim_value else d.dim_param
                     for d in t.type.tensor_type.shape.dim])
           for t in graph.input]
outputs = [(t.name, [d.dim_value if d.dim_value else d.dim_param
                     for d in t.type.tensor_type.shape.dim])
           for t in graph.output]

print("\n── ONNX verification ──────────────────────────────────────")
print(f"  opset     : {model_proto.opset_import[0].version}")
print(f"  file size : {DST_ONNX.stat().st_size / 1024 / 1024:.1f} MB")
for name, shape in inputs:
    print(f"  input  '{name}' shape: {shape}")
for name, shape in outputs:
    print(f"  output '{name}' shape: {shape}")

# Sanity-check: batch dimension must be symbolic (not a fixed integer).
for name, shape in inputs + outputs:
    if shape and isinstance(shape[0], str):
        print(f"  [OK] '{name}' batch dim is symbolic ('{shape[0]}') — dynamic=True confirmed")
    elif shape and shape[0] == 0:
        print(f"  [OK] '{name}' batch dim = 0 (symbolic)")
    elif shape:
        print(f"  [WARN] '{name}' batch dim = {shape[0]} — may be static!")

print("\n[Export] Done — models/yolo11n.onnx ready for TRT engine build.")
