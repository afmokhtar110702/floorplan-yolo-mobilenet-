# YOLOv8 Training for FloorPlanCAD Architecture Dataset

Train YOLOv8 to detect 28 architectural elements in floor plans including doors, windows, stairs, furniture, and fixtures.

## 📊 Dataset

**Source**: [Kaggle - samirshabani/architecture](https://www.kaggle.com/datasets/samirshabani/architecture)

**28 Classes**:
```
Doors: single door, double door, sliding door
Windows: window, bay window, blind window, opening symbol  
Vertical: stair, elevator, escalator
Appliances: gas stove, refrigerator, washing machine
Furniture: sofa, bed, chair, table, cabinets, wardrobe
Fixtures: sink, bath, bath tub, toilets (squat, urinal, toilet)
```

**Format**: YOLOv8 (images + YOLO format labels)
**Size**: 5,308 annotated floor plan images (1000×1000px)

---

## 🚀 Quick Start (Fastest Way)

### Option 1: Simple Python Script

```bash
# Install ultralytics
pip install ultralytics

# Run quick training
python quick_train.py
```

That's it! The model will train and save to `runs/detect/floorplan/weights/best.pt`

### Option 2: Full Featured Script

```bash
# Install requirements
pip install ultralytics opencv-python pillow pyyaml matplotlib

# Run full pipeline
python train_yolov8_floorplan.py
```

This includes:
- ✅ Dataset verification
- ✅ GPU check
- ✅ Training with augmentation
- ✅ Validation
- ✅ Model export (ONNX, TorchScript)
- ✅ Test inference

### Option 3: Jupyter Notebook (Interactive)

```bash
jupyter notebook train_yolov8_floorplan.ipynb
```

Perfect for:
- Experimenting with parameters
- Visualizing results step-by-step
- Understanding the training process

---

## 📦 Installation

### Requirements

```bash
pip install ultralytics opencv-python pillow pyyaml matplotlib
```

### Download Dataset

**Option A: Kaggle API** (Automatic)

1. Get Kaggle API token:
   - Go to https://www.kaggle.com/settings/account
   - Click "Create New API Token"
   - Move `kaggle.json` to `~/.kaggle/`
   - Run: `chmod 600 ~/.kaggle/kaggle.json`

2. Download:
```bash
pip install kaggle
kaggle datasets download -d samirshabani/architecture
unzip architecture.zip
```

**Option B: Manual Download**

1. Go to https://www.kaggle.com/datasets/samirshabani/architecture
2. Click "Download"
3. Extract to `FloorPlanCAD_YOLOv8_Full/`

---

## 📁 Dataset Structure

```
FloorPlanCAD_YOLOv8_Full/
├── data.yaml              # Dataset configuration
├── images/                # Floor plan images (.png)
│   ├── 0000-0001.png
│   ├── 0000-0002.png
│   └── ...
└── labels/                # YOLO format labels (.txt)
    ├── 0000-0001.txt
    ├── 0000-0002.txt
    └── ...
```

**Label Format** (YOLO):
```
class_id x_center y_center width height
```
All values normalized to [0, 1]

---

## 🎯 Training

### Basic Training

```python
from ultralytics import YOLO

# Load model
model = YOLO('yolov8m.pt')

# Train
model.train(
    data='FloorPlanCAD_YOLOv8_Full/data.yaml',
    epochs=150,
    batch=16,
    imgsz=640
)
```

### Recommended Configuration

```python
model.train(
    data='FloorPlanCAD_YOLOv8_Full/data.yaml',
    epochs=150,
    batch=16,
    imgsz=640,
    patience=30,
    
    # Augmentation for floor plans
    degrees=90.0,   # Rotation (important!)
    flipud=0.5,     # Vertical flip
    fliplr=0.5,     # Horizontal flip
    mosaic=1.0,     # Mosaic augmentation
    
    # Optimization
    optimizer='auto',
    lr0=0.01,
    cos_lr=True,
    
    # Output
    project='runs/detect',
    name='floorplan',
    save_period=10
)
```

### Model Sizes

| Model | Parameters | Speed | Accuracy | Best For |
|-------|-----------|-------|----------|----------|
| `yolov8n` | 3.2M | ⚡⚡⚡ | ⭐ | Quick testing |
| `yolov8s` | 11.2M | ⚡⚡ | ⭐⭐ | Fast inference |
| `yolov8m` | 25.9M | ⚡ | ⭐⭐⭐ | **Recommended** |
| `yolov8l` | 43.7M | 🐢 | ⭐⭐⭐⭐ | High accuracy |
| `yolov8x` | 68.2M | 🐢🐢 | ⭐⭐⭐⭐⭐ | Best accuracy |

---

## 📈 Training Tips

### GPU Memory Issues?

Reduce batch size:
```python
batch=8   # Instead of 16
```

Or use smaller model:
```python
model = YOLO('yolov8s.pt')  # Instead of yolov8m
```

### Improve Accuracy?

1. **Train longer**: `epochs=200`
2. **Larger model**: `yolov8l.pt` or `yolov8x.pt`
3. **More augmentation**:
```python
degrees=90.0,
translate=0.2,
scale=0.5,
mosaic=1.0,
mixup=0.1
```

### Faster Training?

1. **Mixed precision**: Automatically enabled
2. **Multiple GPUs**:
```python
device=[0, 1]  # Use GPU 0 and 1
```
3. **Smaller images**:
```python
imgsz=512  # Instead of 640
```

---

## 📊 Evaluate Model

```python
from ultralytics import YOLO

# Load trained model
model = YOLO('runs/detect/floorplan/weights/best.pt')

# Validate
metrics = model.val()

print(f"mAP50: {metrics.box.map50:.4f}")
print(f"mAP50-95: {metrics.box.map:.4f}")
```

---

## 🔮 Inference

### Predict on Single Image

```python
from ultralytics import YOLO

# Load model
model = YOLO('runs/detect/floorplan/weights/best.pt')

# Predict
results = model('floor_plan.png')

# Display results
results[0].show()

# Save results
results[0].save('prediction.jpg')
```

### Batch Prediction

```python
# Predict on multiple images
results = model(['plan1.png', 'plan2.png', 'plan3.png'])

for i, r in enumerate(results):
    r.save(f'prediction_{i}.jpg')
```

### Get Detection Data

```python
results = model('floor_plan.png')

for r in results:
    # Bounding boxes
    boxes = r.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
    
    # Classes
    classes = r.boxes.cls.cpu().numpy()
    
    # Confidences
    confidences = r.boxes.conf.cpu().numpy()
    
    # Class names
    names = r.names
    
    # Print detections
    for box, cls, conf in zip(boxes, classes, confidences):
        class_name = names[int(cls)]
        print(f"{class_name}: {conf:.2f}")
```

---

## 💾 Export Model

### ONNX (Recommended for Deployment)

```python
model = YOLO('runs/detect/floorplan/weights/best.pt')
model.export(format='onnx')
```

### TorchScript

```python
model.export(format='torchscript')
```

### TensorRT (Fastest Inference)

```python
model.export(format='engine')  # Requires TensorRT
```

---

## 📁 Output Structure

After training:

```
runs/detect/floorplan/
├── weights/
│   ├── best.pt           # Best model weights
│   ├── last.pt           # Last epoch weights
│   └── best.onnx         # ONNX export
├── results.png           # Training curves
├── confusion_matrix.png  # Per-class performance
├── F1_curve.png
├── PR_curve.png
├── P_curve.png
└── R_curve.png
```

---

## 🎨 Visualization Examples

### Training Curves

```python
from PIL import Image
import matplotlib.pyplot as plt

img = Image.open('runs/detect/floorplan/results.png')
plt.figure(figsize=(16, 10))
plt.imshow(img)
plt.axis('off')
plt.show()
```

### Confusion Matrix

```python
img = Image.open('runs/detect/floorplan/confusion_matrix.png')
plt.figure(figsize=(14, 14))
plt.imshow(img)
plt.axis('off')
plt.show()
```

---

## 🐛 Troubleshooting

### Issue: "No module named 'ultralytics'"

```bash
pip install ultralytics
```

### Issue: "CUDA out of memory"

Reduce batch size:
```python
batch=8  # or even batch=4
```

### Issue: "No labels found"

Check your dataset structure:
```bash
ls FloorPlanCAD_YOLOv8_Full/labels/
```

Make sure `.txt` files exist and match image names.

### Issue: "Poor performance"

1. Train longer (150+ epochs)
2. Use larger model (yolov8l or yolov8x)
3. Check if augmentation is enabled
4. Verify labels are correct

---

## 📊 Expected Performance

On FloorPlanCAD dataset:

| Model | mAP50 | mAP50-95 | Speed (ms) |
|-------|-------|----------|-----------|
| YOLOv8n | ~0.75 | ~0.50 | 5 |
| YOLOv8s | ~0.80 | ~0.55 | 8 |
| YOLOv8m | ~0.85 | ~0.60 | 15 |
| YOLOv8l | ~0.88 | ~0.63 | 25 |
| YOLOv8x | ~0.90 | ~0.65 | 40 |

*Note: Actual performance depends on training configuration*

---

## 🔗 Useful Resources

- **YOLOv8 Documentation**: https://docs.ultralytics.com
- **FloorPlanCAD Paper**: https://arxiv.org/abs/2105.07147
- **Kaggle Dataset**: https://www.kaggle.com/datasets/samirshabani/architecture
- **Ultralytics GitHub**: https://github.com/ultralytics/ultralytics

---

## 📝 License

Dataset: CC-BY-SA-4.0 (Non-commercial use)
YOLOv8: AGPL-3.0

---

## 🤝 Contributing

Found a bug or have suggestions? Please open an issue!

---

## ⭐ Citation

If you use this in your research:

```bibtex
@InProceedings{Fan_2021_ICCV,
    author    = {Fan, Zhiwen and Zhu, Lingjie and Li, Honghua and Zhu, Siyu and Tan, Ping},
    title     = {FloorPlanCAD: A Large-Scale CAD Drawing Dataset for Panoptic Symbol Spotting},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2021},
    pages     = {10128-10137}
}
```

---

**Happy Training! 🚀**