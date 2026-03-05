"""
Export a pretrained ResNet18 to ONNX format.

Output: ../models/resnet18.onnx  (relative to this script)
"""

import pathlib
import torch
import torchvision.models as models

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR = pathlib.Path(__file__).parent.resolve()
OUTPUT_PATH = SCRIPT_DIR.parent / "models" / "resnet18.onnx"
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ── Model ────────────────────────────────────────────────────────────────────
print("Loading pretrained ResNet18 ...")
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.eval()

# ── Dummy input ──────────────────────────────────────────────────────────────
dummy_input = torch.randn(1, 3, 224, 224)

# ── Export ───────────────────────────────────────────────────────────────────
print(f"Exporting to {OUTPUT_PATH} ...")
# dynamo=False forces the legacy TorchScript-based exporter, which produces a
# single self-contained .onnx file with weights embedded — required by TensorRT.
torch.onnx.export(
    model,
    dummy_input,
    str(OUTPUT_PATH),
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    opset_version=17,
    dynamo=False,
)

print(f"Done. File size: {OUTPUT_PATH.stat().st_size / 1024:.1f} KB")
