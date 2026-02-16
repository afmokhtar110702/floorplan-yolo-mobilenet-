"""
Quick Start: YOLOv8 Training for FloorPlanCAD
Minimal script to start training immediately

IMPORTANT: Run split_dataset.py first to split images into train/val directories
Usage:
    python split_dataset.py          # Split dataset once
    python quicktrain.py             # Start training
"""

from ultralytics import YOLO
import torch
from pathlib import Path

# Monkey-patch to fix CUBLAS error in bbox_decode
import ultralytics.utils.loss as loss_module

original_bbox_decode = loss_module.v8DetectionLoss.bbox_decode


def patched_bbox_decode(self, anchor_points, pred_distri):
    """Patch bbox_decode to use CPU for matmul to avoid CUBLAS error"""
    # Move to CPU for the problematic matmul operation
    pred_dist_cpu = pred_distri.cpu()
    proj_cpu = self.proj.cpu()

    b, a, c = pred_dist_cpu.shape  # batch, anchors, channels
    pred_dist = (
        pred_dist_cpu.view(b, a, 4, c // 4)
        .softmax(3)
        .matmul(proj_cpu.type(pred_dist_cpu.dtype))
    )

    # Move back to original device
    pred_dist = pred_dist.to(pred_distri.device)

    # Continue with rest of the computation on GPU
    return dist2bbox(pred_dist, anchor_points, xywh=False)


from ultralytics.utils.tal import dist2bbox

loss_module.v8DetectionLoss.bbox_decode = patched_bbox_decode

# CUDA stability fixes for GB10 GPU
torch.backends.cuda.matmul.allow_tf32 = (
    False  # Disable TF32 (precision issues with GB10)
)
torch.backends.cudnn.allow_tf32 = False

# Additional CUDA stability fixes
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.cuda.empty_cache()

# Force float32 precision and disable compile
torch.set_default_dtype(torch.float32)
import os

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_USE_CUDA_DSA"] = "1"

# Check GPU
print(f"GPU Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Capability: {torch.cuda.get_device_capability(0)}")
    print(
        "⚠ Note: GB10 has CUDA 12.1, PyTorch supports max 12.0 - using stability fixes"
    )

# Configuration
DATA_YAML = "/home/amir/Desktop/floorplan/YoLov8/FloorPlanCAD_YOLOv8_Full/data.yaml"
DATASET_ROOT = Path("/home/amir/Desktop/floorplan/YoLov8/FloorPlanCAD_YOLOv8_Full")
MODEL = "yolov8n.pt"  # Use nano instead of medium (more stable with GB10)
EPOCHS = 50
BATCH = 8  # Further reduced for GB10 CUDA stability
IMG_SIZE = 640

# Verify split was performed
train_dir = DATASET_ROOT / "images" / "train"
val_dir = DATASET_ROOT / "images" / "val"

if not train_dir.exists() or not val_dir.exists():
    print("⚠ Error: Dataset not split!")
    print(f"  Expected train dir: {train_dir}")
    print(f"  Expected val dir: {val_dir}")
    print("\nRun split_dataset.py first:")
    print("  python split_dataset.py")
    exit(1)

train_count = len(list(train_dir.glob("*.png")))
val_count = len(list(val_dir.glob("*.png")))
print(f"\n✓ Dataset split verified:")
print(f"  Train images: {train_count}")
print(f"  Val images: {val_count}")

print(f"\nStarting training...")
print(f"Model: {MODEL}")
print(f"Epochs: {EPOCHS}")
print(f"Batch size: {BATCH}")
print(f"Image size: {IMG_SIZE}")

# Load model
model = YOLO(MODEL)

# Train
results = model.train(
    data=DATA_YAML,
    epochs=EPOCHS,
    batch=BATCH,
    imgsz=IMG_SIZE,
    patience=30,
    # Augmentation for floor plans
    degrees=90.0,  # Important: floor plans can be rotated
    flipud=0.5,  # Vertical flip
    fliplr=0.5,  # Horizontal flip
    # GPU/CUDA fixes for GB10 (CUDA 12.1 compatibility)
    amp=False,  # Disable Automatic Mixed Precision (fixes CUBLAS error)
    half=False,  # Use FP32 instead of FP16
    device=0,  # Use GPU with reduced settings
    workers=8,  # Reduce workers (helps with CUDA stability)
    cache=False,  # Disable cache (can cause memory issues)
    # Optimization
    optimizer="SGD",  # Use SGD instead of auto (avoids Muon optimizer CUBLAS error)
    lr0=0.01,
    cos_lr=True,
    # Save settings
    save_period=10,
    project="runs/detect",
    name="floorplan",
    exist_ok=True,
    pretrained=True,
    verbose=True,
)

print("\n✓ Training completed!")
print(f"Best model: runs/detect/floorplan/weights/best.pt")

# Validate
metrics = model.val()
print(f"\nValidation mAP50: {metrics.box.map50:.4f}")
print(f"Validation mAP50-95: {metrics.box.map:.4f}")

# Test inference
print("\nRunning test inference...")
test_images = list((val_dir).glob("*.png"))
if test_images:
    test_image = str(test_images[0])
    test_results = model(test_image)
    test_results[0].save("test_prediction.jpg")
    print(f"✓ Test prediction saved to: test_prediction.jpg")
    print(f"  (Tested on: {Path(test_image).name})")
else:
    print("⚠ No test images found in val set")
