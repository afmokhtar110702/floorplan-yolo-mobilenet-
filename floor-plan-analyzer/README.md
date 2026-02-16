# Floor Plan Analyzer - Phase 1 Implementation

AI-powered system for automatic void detection and area calculation in commercial floor plans.

## Overview

This project implements an AI model to analyze architectural floor plans (PDFs) and automatically:
- Detect and segment void spaces (elevators, escalators, stairs, atriums, shafts)
- Calculate total floor area and void areas
- Generate detailed area reports

**Phase 1 Focus**: Baseline void detection using FloorPlanCAD dataset (15,663 pre-annotated floor plans)

## Quick Start

### 1. Setup Environment

```bash
# Clone repository
cd /home/amir/Desktop/floorplan/floor-plan-analyzer

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Download FloorPlanCAD Dataset

```bash
# Run the exploration notebook to download dataset
jupyter notebook notebooks/01_explore_floorplancad.ipynb
```

Or via Python:
```python
import fiftyone as fo
from fiftyone.utils.huggingface import load_from_hub

dataset = load_from_hub("Voxel51/FloorPlanCAD")
```

### 3. Train Baseline Models

```bash
# Train dual models (ResNet50 + MobileNetV2)
python scripts/train.py --config config/model_config.yaml
```

### 4. Evaluate Model

```bash
python scripts/evaluate.py --checkpoint models/checkpoints/best_model.pth
```

## Project Structure

```
floor-plan-analyzer/
├── config/               # Configuration files
│   ├── config.yaml       # General config
│   └── model_config.yaml # Model training config
├── data/                 # Data directory
│   ├── raw/              # Raw PDFs and images
│   ├── processed/        # Processed data
│   └── annotations/      # Custom annotations
├── docs/                 # Documentation
├── models/               # Saved models
│   └── checkpoints/      # Model checkpoints
├── notebooks/            # Jupyter notebooks
├── scripts/              # Training and evaluation scripts
├── src/                  # Source code
│   ├── data/             # Dataset loaders
│   ├── models/           # Model architectures
│   ├── preprocessing/    # PDF and image processing
│   └── utils/            # Utilities
└── tests/                # Unit tests
```

## Key Features

### Phase 1 (Month 1)

- [x] FloorPlanCAD dataset integration (15,663 samples)
- [x] Dual-model training (U-Net ResNet50 + MobileNetV2)
- [x] Void detection for: elevator, escalator, stair, parking
- [x] PDF to image conversion
- [x] Manual scale input (CLI/GUI)
- [ ] Custom void type annotation (atrium, shaft, etc.)

### Target Metrics

- **Void Detection Accuracy**: 85-90% IoU (ResNet50), 80-85% IoU (MobileNetV2)
- **Area Calculation Error**: <5% MAPE
- **Processing Time**: <2 minutes per floor plan

## Void Classes

### FloorPlanCAD Pre-labeled Classes
- `elevator` - Elevator shafts
- `escalator` - Escalator voids
- `stair` - Stairwells
- `parking` - Parking areas (configurable)

### Custom Classes (To be annotated)
- `atrium` - Large multi-floor open spaces
- `mechanical_shaft` - HVAC/utility shafts
- `open_to_below` - Architectural voids
- `light_well` - Vertical light shafts

## Usage Examples

### Analyze a Floor Plan

```python
from src.preprocessing.pdf_processor import PDFProcessor
from src.models.segmentation_model import FloorPlanSegmenter

# Process PDF
processor = PDFProcessor()
images = processor.extract_pages("floor_plan.pdf")

# Segment voids
model = FloorPlanSegmenter.load_checkpoint("models/checkpoints/best_model.pth")
results = model.predict(images[0])

# Calculate areas
total_area = results['total_area_sqm']
void_area = results['void_area_sqm']
net_area = total_area - void_area

print(f"Net Area: {net_area:.2f} m²")
```

### Custom Annotation Workflow

1. Collect mall floor plans (10-20 initially)
2. Use CVAT or LabelMe for annotation
3. Export in COCO format
4. Run fine-tuning: `python scripts/finetune.py --custom-data data/annotations/custom_voids.json`

## Development

### Run Tests

```bash
pytest tests/
```

### Code Formatting

```bash
black src/ scripts/
isort src/ scripts/
flake8 src/ scripts/
```

## Hardware Requirements

- **GPU**: NVIDIA RTX 3090 or better (24GB VRAM)
- **RAM**: 64GB recommended
- **Storage**: 100GB+ (dataset + models)

## License

CC-BY-SA-4.0 (FloorPlanCAD dataset)

## Contact

Project Lead: [Your Name]
ML Engineer: [Engineer Name]

## References

- FloorPlanCAD Dataset: https://huggingface.co/datasets/Voxel51/FloorPlanCAD
- Project Plan: `/planning/floor_plan_ai_project_plan.md`
