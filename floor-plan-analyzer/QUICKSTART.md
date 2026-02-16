# Phase 1 Implementation - Quick Start Guide

## ✅ Implementation Complete!

All Phase 1 code and infrastructure has been successfully implemented. Here's what you have now:

## 📁 Project Structure Created

```
floor-plan-analyzer/
├── config/
│   ├── config.yaml              # General configuration
│   └── model_config.yaml        # Model training configuration (dual models)
├── data/
│   ├── raw/                     # Raw PDFs and images
│   ├── processed/               # Processed data
│   └── annotations/             # Custom annotations & scales.json
├── docs/
│   └── annotation_guidelines.md # Complete annotation guidelines
├── models/
│   └── checkpoints/             # Model checkpoints (auto-saved)
├── notebooks/
│   └── 01_explore_floorplancad.ipynb  # Dataset exploration
├── scripts/
│   ├── train.py                 # Dual-model training script
│   └── evaluate.py              # Model evaluation script
├── src/
│   ├── data/
│   │   ├── floorplancad_dataset.py    # PyTorch Dataset for FloorPlanCAD
│   │   └── transforms.py              # Albumentations pipelines
│   ├── preprocessing/
│   │   ├── pdf_processor.py           # PDF to image conversion
│   │   └── scale_detector.py          # Manual/auto scale detection
│   └── utils/
│       ├── metrics.py                  # IoU, Dice, F1, confusion matrix
│       └── visualization.py            # Plotting functions
├── requirements.txt             # All dependencies
├── setup.py                     # Package setup
├── .gitignore                   # Git ignore rules
└── README.md                    # Project documentation
```

## 🚀 Next Steps (Week 1)

### Step 1: Setup Environment (15 min)

```bash
cd /home/amir/Desktop/floorplan/floor-plan-analyzer

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Verify GPU
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### Step 2: Download FloorPlanCAD Dataset (30-60 min)

```bash
# Open the exploration notebook
jupyter notebook notebooks/01_explore_floorplancad.ipynb

# Run all cells to:
# - Download dataset (15,663 samples)
# - Analyze commercial vs residential split
# - Visualize void annotations
# - Make CRITICAL DECISION on annotation count (10-20 or 30-50)
```

**Critical Decision Point**: After running the notebook, you'll know if commercial coverage is >20%
- ✅ If YES → Annotate **10-20** mall plans
- ❌ If NO → Annotate **30-50** mall plans

### Step 3: Train Baseline Models (Week 2, ~8-12 hours GPU time)

```bash
# Train both models (ResNet50 + MobileNetV2)
python scripts/train.py --config config/model_config.yaml --model both

# Or train individually:
# python scripts/train.py --model resnet50
# python scripts/train.py --model mobilenet_v2
```

**Expected Results**:
- ResNet50: 85-90% IoU (accuracy-focused)
- MobileNetV2: 80-85% IoU (speed-focused, 2-3x faster)

### Step 4: Evaluate Models

```bash
# Evaluate ResNet50
python scripts/evaluate.py \
    --checkpoint models/checkpoints/resnet50_*/best_model.pth \
    --output results/resnet50 \
    --save-predictions

# Evaluate MobileNetV2
python scripts/evaluate.py \
    --checkpoint models/checkpoints/mobilenet_v2_*/best_model.pth \
    --output results/mobilenet_v2 \
    --save-predictions
```

### Step 5: Annotate Custom Void Types (Week 3-4)

1. **Collect mall floor plans** (10-20 or 30-50 based on Week 1 decision)
2. **Setup annotation tool**:
   ```bash
   # CVAT (Docker)
   docker run -d -p 8080:8080 cvat/server:latest
   
   # Or LabelMe (Python)
   pip install labelme
   labelme data/raw/mall_plans/
   ```
3. **Annotate using guidelines**: [docs/annotation_guidelines.md](docs/annotation_guidelines.md)
4. **Export annotations**: Save to `data/annotations/custom_voids.json`

### Step 6: Fine-tune on Custom Data (Week 3-4)

```bash
# TODO: Create finetune.py script in Week 3
# This will merge FloorPlanCAD + custom annotations and fine-tune both models
```

## 📊 Model Configuration

### Dual-Model Training

The system trains **two models in parallel**:

| Model | Encoder | Batch Size | Target IoU | Use Case |
|-------|---------|-----------|-----------|----------|
| **Primary** | ResNet50 | 8 | 85-90% | Accuracy-focused, production quality |
| **Secondary** | MobileNetV2 | 16 | 80-85% | Speed-focused, 2-3x faster inference |

### Classes

- **Background** (0): Non-floor areas
- **Floor** (1): Usable floor space
- **Elevator** (2): Elevator shafts (FloorPlanCAD)
- **Escalator** (3): Escalator voids (FloorPlanCAD)
- **Stair** (4): Stairwells (FloorPlanCAD)
- **Parking** (5): Parking areas (FloorPlanCAD)
- **Atrium** (6): Large multi-floor voids (custom)
- **Mechanical Shaft** (7): HVAC/utility shafts (custom)
- **Open-to-Below** (8): Architectural voids (custom)
- **Light Well** (9): Light shafts (custom)

## 🔧 Configuration Files

### config/config.yaml
- Dataset paths and splits
- Preprocessing settings (DPI, resize, normalization)
- Scale detection mode (manual/auto)
- Logging settings

### config/model_config.yaml
- Dual model architectures (ResNet50 + MobileNetV2)
- Training hyperparameters (epochs, batch sizes, learning rates)
- Augmentation pipeline
- Loss function (Dice + Focal, 0.7/0.3 weighting)
- Validation frequency and metrics

## 📈 Expected Timeline

### Week 1: Setup & Exploration (40 hours)
- ✅ **Day 1-2**: Environment setup, dependency installation
- ✅ **Day 3-4**: Download and explore FloorPlanCAD dataset
- ✅ **Day 5**: Commercial coverage validation → Annotation decision

### Week 2: Baseline Training (40 hours)
- **Day 1-2**: Train ResNet50 model (50-100 epochs, ~6 hours GPU)
- **Day 3-4**: Train MobileNetV2 model (50-100 epochs, ~4 hours GPU)
- **Day 5**: Evaluate both models, error analysis

### Week 3-4: Custom Annotation & Fine-tuning (80 hours)
- **Week 3**: Collect and annotate mall plans (10-20 or 30-50)
- **Week 4**: Fine-tune both models on combined dataset

## 🎯 Success Criteria

### Week 2 MVP Targets
- ✅ Baseline models trained on FloorPlanCAD
- ✅ 85%+ IoU on elevator/escalator/stair (ResNet50)
- ✅ 80%+ IoU on elevator/escalator/stair (MobileNetV2)
- ✅ Successful tests on 5-10 mall samples

### End of Month 1 Targets
- ✅ All FloorPlanCAD classes working (elevator, escalator, stair, parking)
- ✅ Custom void types annotated (atrium, shaft, open-to-below, light_well)
- ✅ Fine-tuned models achieving 85-90% IoU (ResNet50), 80-85% IoU (MobileNetV2)
- ✅ Area calculation validated on ground truth

## 🆘 Troubleshooting

### CUDA Out of Memory
```bash
# Reduce batch size in config/model_config.yaml
batch_size:
  resnet50: 4  # Instead of 8
  mobilenet_v2: 8  # Instead of 16
```

### Dataset Download Issues
```bash
# Check FiftyOne cache
python -c "import fiftyone as fo; print(fo.config.dataset_zoo_dir)"

# Clear and re-download if needed
rm -rf ~/.fiftyone/
```

### Training Too Slow
- Use MobileNetV2 only for faster iteration
- Reduce image size from 512x512 to 256x256
- Enable mixed precision training (already enabled by default)

## 📞 Support

- **Planning Document**: [/planning/floor_plan_ai_project_plan.md](../planning/floor_plan_ai_project_plan.md)
- **Annotation Guidelines**: [docs/annotation_guidelines.md](docs/annotation_guidelines.md)
- **FloorPlanCAD Dataset**: https://huggingface.co/datasets/Voxel51/FloorPlanCAD

## ✨ Key Features Implemented

✅ **Dual-model training** (accuracy vs speed tradeoff)  
✅ **FloorPlanCAD integration** (15,663 pre-annotated samples)  
✅ **Two-phase scale detection** (manual Phase 1, auto Phase 2)  
✅ **Conditional annotation strategy** (10-20 or 30-50 based on coverage)  
✅ **Complete evaluation pipeline** (IoU, Dice, F1, confusion matrix)  
✅ **Visualization tools** (prediction comparisons, metrics plots)  
✅ **Comprehensive documentation** (annotation guidelines, README)  

---

**Last Updated**: February 16, 2026  
**Status**: ✅ Phase 1 Implementation Complete - Ready for Week 1 Execution
