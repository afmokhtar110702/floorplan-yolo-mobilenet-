# AI Floor Plan Area Calculation System - Project Plan

## Executive Summary

**Project Goal**: Develop an AI-powered system that can automatically analyze architectural floor plans (PDF format) and calculate total floor area while excluding void spaces, parking areas, and other non-usable spaces.

**Key Innovation**: Leverage the FloorPlanCAD dataset (15,663 pre-annotated real-world CAD drawings) to dramatically reduce development time and cost.

**Target Accuracy**: 90%+ for production use  
**Timeline**: 4 months for production-ready system (reduced from typical 6-month timeline)  
**Primary Use Case**: Commercial building floor plans (malls, office buildings)  
**Cost Savings**: ~$150,000 in annotation costs saved by using FloorPlanCAD

**Strategic Advantage**:
- **15,663 pre-annotated floor plans** including commercial buildings (malls, offices, hospitals, schools)
- **Pre-trained on void-related classes**: elevators, escalators, stairs, parking
- **Only 10-20 custom annotations needed** (scales to 30-50 if commercial coverage <20%)
- **4-month delivery** vs. 6+ months building from scratch
- **31% cost reduction** ($132K vs $192K)
- **Dual-model training**: ResNet50 (accuracy) + MobileNetV2 (speed)

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Technical Requirements](#technical-requirements)
3. [Data Strategy](#data-strategy)
4. [Technical Approaches](#technical-approaches)
5. [Development Roadmap](#development-roadmap)
6. [Implementation Details](#implementation-details)
7. [Evaluation & Testing](#evaluation--testing)
8. [Deployment Strategy](#deployment-strategy)
9. [Risk Management](#risk-management)
10. [Resources & Budget](#resources--budget)

---

## Project Overview

### Problem Statement

Current floor plan area calculations are:
- Manual and time-consuming
- Prone to human error
- Inconsistent across different analysts
- Difficult to scale for large projects with multiple floors

### Solution

An AI system that:
1. Accepts PDF floor plans as input
2. Automatically detects and extracts individual floor plan images
3. Identifies scale information
4. Segments floor areas vs. void areas
5. Calculates net usable area in square meters/feet
6. Generates detailed reports with area breakdowns

### Success Metrics

| Metric | Target | Measurement Method |
|--------|--------|-------------------|
| Area Calculation Accuracy | <5% error | MAE vs. manual calculations |
| Void Detection Accuracy | >90% IoU | Intersection over Union |
| Scale Detection Success | >95% | Percentage of correct extractions |
| Processing Time | <2 min/floor | End-to-end pipeline |
| User Satisfaction | >4.0/5.0 | Post-deployment surveys |

---

## Technical Requirements

### Functional Requirements

#### Input Requirements
- **Format**: PDF files (architectural drawings)
- **Size**: Up to 50MB per file, 20+ pages
- **Resolution**: Various (system should handle 72-600 DPI)
- **Standards**: Support for multiple architectural drawing standards

#### Output Requirements
- **Area Metrics**:
  - Total floor area
  - Void area (broken down by type)
  - Net usable area
  - Area by room/zone (optional)
- **Format**: JSON, CSV, PDF report
- **Visualization**: Annotated floor plan showing detected voids

#### Processing Requirements
- Batch processing capability
- Progress tracking for large files
- Error handling and reporting
- Audit trail for calculations

### Non-Functional Requirements

| Requirement | Specification |
|------------|---------------|
| Performance | Process 1 floor plan page in <2 minutes |
| Scalability | Handle 100+ concurrent users |
| Accuracy | 90%+ void detection, <5% area calculation error |
| Reliability | 99.5% uptime for production system |
| Security | Data encryption at rest and in transit |
| Usability | No technical knowledge required for basic use |

### Technical Constraints

- Must work on floor plans without perfect CAD-level precision
- Handle scanned/photographed plans (lower quality)
- Support multiple languages for text labels (English, Malay, Chinese, etc.)
- Work with plans that have incomplete or missing scale information
- Handle irregular building shapes and complex layouts

---

## Data Strategy

### Data Collection Plan

#### Phase 1: Initial Dataset (Months 1-2)
**Target**: 15,663+ base floor plans + 10-20 custom annotations (conditional scale-up to 30-50)

**Primary Source - FloorPlanCAD (Recommended)**:
1. **FloorPlanCAD Dataset** ⭐ **PRIMARY DATASET**
   - **Size**: 15,663 real-world CAD drawings
   - **Source**: HuggingFace (Voxel51/FloorPlanCAD)
   - **Format**: PNG images (1000×1000px) with instance segmentation masks
   - **Building Types**: Commercial (malls, offices, hospitals, schools) + Residential
   - **Annotations**: 30 object classes with line-grained instance masks
   - **Relevant Classes for Void Detection**:
     * `elevator` - Elevator shafts
     * `escalator` - Escalator voids
     * `stair` - Stairwells
     * `parking` - Parking areas (configurable as void/non-void)
     * `wall` - Structural boundaries (stuff class)
   - **License**: CC-BY-SA-4.0 (Non-commercial use)
   - **Quality**: Professional production CAD drawings from 100+ architectural projects
   - **Advantage**: Saves 80%+ of annotation effort, includes commercial buildings similar to your mall use case

2. **Supplementary datasets** (Optional):
   - RPLAN (80K plans, residential only, pickle format) - For additional training variety
   - CubiCasa5k (5K residential plans) - For residential diversity

3. **Custom annotations for your specific use case** (UPDATED - Conditional Approach):
   - **10-20 mall floor plans** (initial, if FloorPlanCAD commercial coverage >20%)
   - **Scale up to 30-50 plans** (if commercial coverage <20%)
   - Focus on void types NOT in FloorPlanCAD:
     * Atriums (large open voids)
     * Mechanical shafts
     * Open-to-below areas
     * Custom void definitions specific to your needs

**Breakdown** (UPDATED):
- **FloorPlanCAD baseline**: 15,663 plans (ready to use)
- **Custom commercial mall plans**: 10-20 plans (initial, scales to 30-50 based on validation)
- **Custom edge cases**: 10 plans (complex voids, irregular shapes)
- **Validation set**: 20 plans (held-out for testing)

#### Phase 2: Expansion Dataset (Months 3-4)
**Target**: FloorPlanCAD (15,663) + 50-70 custom annotations

**Focus**:
- Fine-tune on 30-50 additional custom mall/commercial plans (if needed)
- Collect edge cases and difficult examples
- Expand void type coverage beyond FloorPlanCAD classes

#### Phase 3: Production Dataset (Months 5-6)
**Target**: FloorPlanCAD (15,663) + 70-100 custom annotations + validation set

**Final composition**:
- **Base training**: FloorPlanCAD (15,663 plans)
- **Fine-tuning**: 70-100 custom commercial floor plans
- **Validation**: 50 diverse held-out plans
- **Test set**: 30 plans for final evaluation

### Data Annotation Guidelines

#### Annotation Tools
**Primary**: LabelMe, CVAT, or Roboflow

**Alternative**: Custom annotation tool if needed

#### Annotation Schema

**FloorPlanCAD Pre-annotated Classes (30 total)**:
```
Doors (3): single_door, double_door, sliding_door
Windows (4): window, bay_window, blind_window, opening_symbol
Stairs (1): stair
Home Appliances (3): gas_stove, refrigerator, washing_machine
Furniture (11): sofa, bed, chair, table, bedside_cupboard, tv_cabinet, 
                half_height_cabinet, high_cabinet, wardrobe, sink, bath
Equipment (6): bath_tub, squat_toilet, urinal, toilet, elevator, escalator
Stuff Classes (2): wall, parking
```

**Custom Annotation Schema for Your Mall Plans**:
```json
{
  "floor_plan_id": "unique_id",
  "page_number": 1,
  "source": "custom" | "floorplancad",
  "scale": {
    "ratio": "1:400",
    "detected": true,
    "confidence": 0.95
  },
  "regions": [
    {
      "id": "region_001",
      "type": "floor",
      "polygon": [[x1,y1], [x2,y2], ...],
      "area_sqm": 1250.5
    },
    {
      "id": "void_001",
      "type": "void",
      "subtype": "atrium" | "elevator" | "escalator" | "shaft" | "stair" | "open_to_below",
      "polygon": [[x1,y1], [x2,y2], ...],
      "area_sqm": 120.3,
      "source_class": "elevator"  # If from FloorPlanCAD
    }
  ],
  "total_area_sqm": 1250.5,
  "void_area_sqm": 120.3,
  "net_area_sqm": 1130.2
}
```

#### Area Categories

**Countable Areas** (Included in net floor area):
- Retail/commercial spaces
- Corridors and circulation
- Restrooms (toilet, urinal, squat_toilet, bath_tub from FloorPlanCAD)
- Service areas
- Storage rooms
- Offices
- Furniture areas (sofa, bed, chair, table, cabinets from FloorPlanCAD)

**Void Areas - FloorPlanCAD Pre-labeled** (Non-countable):
- **Elevator shafts** (`elevator` class)
- **Escalator voids** (`escalator` class)
- **Stairwells** (`stair` class)

**Void Areas - Require Custom Annotation**:
- **Atriums** (large open multi-floor voids)
- **Mechanical shafts** (HVAC, plumbing, electrical)
- **Open-to-below spaces** (architectural features)
- **Outdoor terraces** (marked as void)
- **Light wells** (vertical open spaces)

**Special Cases** (configurable):
- **Parking areas** (`parking` class from FloorPlanCAD - can be included or excluded)
- **Ramps** (typically countable, but configurable)
- **Loading docks** (configurable)

**Structural Elements** (Not counted as floor area):
- **Walls** (`wall` class from FloorPlanCAD)
- **Doors** (single_door, double_door, sliding_door)
- **Windows** (window, bay_window, etc.)

#### Quality Control

**For FloorPlanCAD data**:
- Pre-annotated by 11 specialist annotators (1,000+ hours)
- Already validated and quality-controlled
- Focus on understanding class mappings to your void definitions
- Verify mask quality for elevator, escalator, stair classes

**For custom annotations**:
- Minimum 2 reviewers per annotation
- Cross-validation of area calculations
- Consistency checks across floors
- Edge case documentation
- Validation against FloorPlanCAD annotation standards

**Metrics tracked**:
- Inter-annotator agreement (target: >95%)
- Annotation time per plan
- Common error patterns
- Class distribution balance

### Data Management

#### Storage Structure
```
floor_plan_dataset/
├── raw/
│   ├── pdfs/
│   └── images/
├── annotations/
│   ├── json/
│   └── masks/
├── processed/
│   ├── train/
│   ├── val/
│   └── test/
└── metadata/
    ├── statistics.json
    └── changelog.md
```

#### Version Control
- Use DVC (Data Version Control) for dataset versioning
- Track annotation changes
- Maintain data lineage

#### Data Splits
- Training: 70%
- Validation: 15%
- Test: 15%

**Stratification by**:
- Building type
- Complexity level
- Quality (CAD vs. scanned)

---

## Technical Approaches

### Approach Comparison Matrix

| Approach | Complexity | Accuracy | Training Data | Time to MVP | Best For |
|----------|-----------|----------|---------------|-------------|----------|
| **FloorPlanCAD + Fine-tune** ⭐ | Low-Medium | 90-95% | 15K pre-labeled + 50 custom | 3-4 weeks | **RECOMMENDED** - Production quality with minimal effort |
| **Classical CV** | Low | 70-80% | None | 2 weeks | Quick prototype |
| **SAM + Classifier** | Medium | 85-90% | 30-50 samples | 4-6 weeks | Flexible solution |
| **CubiCasa Fine-tune** | Medium | 85-90% | 5K + 50-100 samples | 6-8 weeks | Residential focus |
| **Custom Deep Learning** | High | 95%+ | 200+ samples | 3-4 months | Enterprise solution |
| **Hybrid (Recommended if no FloorPlanCAD)** | Medium-High | 90-95% | 100 samples | 8-10 weeks | Best balance without existing dataset |

### Recommended: FloorPlanCAD + Fine-tuning Approach ⭐

**Why This is Now the Best Approach**:
- **15,663 pre-annotated floor plans** including commercial buildings (malls, offices, hospitals)
- **Already includes void-related classes**: elevator, escalator, stair, parking
- **Professional CAD quality** from real-world architectural projects
- **Instance segmentation ready** with pixel-perfect masks
- **Saves 80%+ annotation effort** - only 10-20 custom annotations needed (vs 500+ from scratch)
- **Proven quality**: 11 specialist annotators, 1,000+ hours of annotation work
- **3-4 week timeline** vs. 8-10 weeks building from scratch
- **Dual-model training**: U-Net ResNet50 (accuracy) + U-Net MobileNetV2 (speed) in parallel

**Architecture Overview**:

```
┌─────────────┐
│   PDF File  │
└──────┬──────┘
       │
       ▼
┌─────────────────────┐
│  PDF to Image       │
│  (pdf2image)        │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│          Parallel Processing        │
├─────────────────┬───────────────────┤
│                 │                   │
│  ┌──────────┐  │  ┌─────────────┐  │
│  │   OCR    │  │  │ Layout Det. │  │
│  │ (Scale)  │  │  │  (Optional) │  │
│  └────┬─────┘  │  └──────┬──────┘  │
│       │        │         │          │
└───────┼────────┴─────────┼──────────┘
        │                  │
        └────────┬─────────┘
                 ▼
        ┌────────────────────────┐
        │  FloorPlanCAD Model    │
        │  (Pre-trained U-Net)   │
        │  Fine-tuned on custom  │
        │  void types            │
        └────────┬───────────────┘
                 │
                 ▼
        ┌────────────────┐
        │ Void Detection │
        │ & Classification│
        │ - Elevator ✓   │
        │ - Escalator ✓  │
        │ - Stair ✓      │
        │ - Atrium (new) │
        │ - Shaft (new)  │
        └────────┬───────┘
                 │
                 ▼
        ┌────────────────┐
        │ Post-Process   │
        │ & Geometry     │
        └────────┬───────┘
                 │
                 ▼
        ┌────────────────┐
        │ Area Calculate │
        │ & Report Gen.  │
        └────────┬───────┘
                 │
                 ▼
        ┌────────────────┐
        │ JSON/PDF Output│
        └────────────────┘
```

#### Implementation Strategy

**Step 1: Load FloorPlanCAD (Week 1)**
```python
# Install FiftyOne
pip install fiftyone

# Load pre-annotated dataset
import fiftyone as fo
from fiftyone.utils.huggingface import load_from_hub

dataset = load_from_hub("Voxel51/FloorPlanCAD")
# Contains 15,663 annotated floor plans with:
# - elevator, escalator, stair, parking classes
# - Instance segmentation masks
# - 1000×1000px images
```

**Step 2: Convert to Training Format (Week 1)**
```python
# Map FloorPlanCAD classes to void categories
VOID_CLASSES = {
    'elevator': 'elevator_shaft',
    'escalator': 'escalator_void', 
    'stair': 'stairwell',
    'parking': 'parking_area'  # configurable
}

# Convert FiftyOne → PyTorch Dataset
class FloorPlanCADVoidDataset(Dataset):
    def __init__(self, fiftyone_dataset, void_classes):
        self.samples = list(fiftyone_dataset)
        self.void_classes = void_classes
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = load_image(sample.filepath)
        
        # Extract void masks from FloorPlanCAD annotations
        void_mask = self.extract_void_mask(sample, self.void_classes)
        
        return {'image': image, 'void_mask': void_mask}
```

**Step 3: Train Baseline Models (Week 2)** - DUAL TRAINING
```python
# Train TWO models in parallel for accuracy vs speed tradeoff

# Model 1: U-Net ResNet50 (Primary - Accuracy)
model_resnet50 = smp.Unet(
    encoder_name="resnet50",
    encoder_weights="imagenet",
    classes=len(VOID_CLASSES) + 1,  # Background + void types
    activation='softmax'
)

# Model 2: U-Net MobileNetV2 (Secondary - Speed)
model_mobilenet = smp.Unet(
    encoder_name="mobilenet_v2",
    encoder_weights="imagenet",
    classes=len(VOID_CLASSES) + 1,
    activation='softmax'
)

# Train both on 15,663 FloorPlanCAD samples
# Target ResNet50: 85-90% IoU, MobileNetV2: 80-85% IoU (2-3x faster)
```

**Step 4: Annotate Custom Void Types (Week 2-3)** - CONDITIONAL APPROACH
```python
# Only annotate void types NOT in FloorPlanCAD:
custom_void_types = [
    'atrium',           # Large multi-floor open spaces
    'mechanical_shaft', # HVAC/utility shafts
    'open_to_below',    # Architectural voids
    'light_well'        # Vertical light shafts
]

# STEP 1: Validate FloorPlanCAD commercial coverage
# If commercial coverage >20%: Annotate 10-20 mall floor plans
# If commercial coverage <20%: Annotate 30-50 mall floor plans
# Tools: LabelMe, CVAT, or Roboflow
```

**Step 5: Fine-tune on Custom Data (Week 3-4)**
```python
# Combine datasets
combined_dataset = FloorPlanCAD_data + Custom_mall_data

# Fine-tune model
model.load_state_dict(torch.load('floorplancad_baseline.pth'))

# Fine-tune with lower learning rate
optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

# Train for 20-30 epochs
# Target: 90-95% accuracy on all void types
```

**Step 6: Production Deployment (Week 4)**
```python
# Complete pipeline
class FloorPlanAnalyzer:
    def __init__(self):
        self.model = load_finetuned_model('final_model.pth')
        self.scale_detector = ScaleDetector()
    
    def analyze(self, pdf_path):
        images = pdf_to_images(pdf_path)
        results = []
        
        for img in images:
            # Detect scale
            scale = self.scale_detector.detect(img)
            
            # Segment voids
            void_mask = self.model.predict(img)
            
            # Calculate areas
            total_area = calculate_area(img, scale)
            void_area = calculate_void_area(void_mask, scale)
            net_area = total_area - void_area
            
            results.append({
                'total_area': total_area,
                'void_area': void_area,
                'net_area': net_area
            })
        
        return results
```



#### Component Breakdown

**1. PDF Processing Module**
- **Tool**: PyMuPDF (fitz) or pdf2image
- **Function**: Extract high-res images (300 DPI)
- **Output**: Individual floor plan images

**2. Scale Detection Module** - TWO-PHASE APPROACH
- **Phase 1 (Month 1-2, Week 1-4)**: Manual scale input via CLI/GUI prompt
  - User enters "1:400" for each floor plan during validation
  - Stored in data/annotations/scales.json
  - De-risks baseline model training from scale detection complexity
- **Phase 2 (Month 2, Week 5-6)**: Automated OCR detection
  - **Method**: OCR (EasyOCR/PaddleOCR) + Pattern Matching
  - **Patterns**: "Scale 1:XXX", "1:XXX", scale bar with dimensions, grid references
  - **Confidence scoring** and fallback to manual input

**3. FloorPlanCAD Segmentation Module** ⭐ **NEW** - DUAL MODELS
- **Base Model**: Trained on FloorPlanCAD (15,663 samples)
- **Architecture Options**:
  - **Primary**: U-Net with ResNet50 encoder (accuracy-optimized, 85-90% IoU target)
  - **Secondary**: U-Net with MobileNetV2 encoder (speed-optimized, 2-3x faster, 80-85% IoU target)
- **Pre-trained Classes**:
  - Elevator shafts
  - Escalator voids
  - Stairwells
  - Parking areas
  - Walls (structural)
  - 25+ other furniture/fixture classes
- **Fine-tuning**: Add custom void types (atrium, mechanical shaft, etc.) - 10-20 samples initially
- **Output**: Multi-class segmentation mask
- **Deployment Decision**: Choose ResNet50 or MobileNetV2 based on accuracy vs speed requirements (Month 4)

**4. Void Classification Module**
- **Purpose**: Map segmented regions to void categories
- **Classes**:
  - FloorPlanCAD native: elevator, escalator, stair, parking
  - Custom additions: atrium, mechanical_shaft, open_to_below, light_well
- **Method**: Post-classification of segmented regions

**5. Post-Processing Module**
- **Tools**: OpenCV, Shapely
- **Functions**:
  - Clean up segmentation artifacts
  - Convert masks to polygons
  - Merge adjacent regions of same type
  - Remove noise and small artifacts
  - Separate overlapping instances

**6. Area Calculation Module**
- **Tool**: Shapely for geometric calculations
- **Process**:
  ```python
  # Count pixels by class
  floor_pixels = count_pixels(floor_mask)
  void_pixels_by_type = {
      'elevator': count_pixels(elevator_mask),
      'escalator': count_pixels(escalator_mask),
      'atrium': count_pixels(atrium_mask),
      # ... etc
  }
  
  # Convert to real-world area using scale
  pixels_per_sqm = calculate_from_scale(scale_ratio)
  
  total_area_sqm = floor_pixels / pixels_per_sqm
  void_area_sqm = sum(void_pixels_by_type.values()) / pixels_per_sqm
  net_area_sqm = total_area_sqm - void_area_sqm
  ```

**7. Report Generation Module**
- **Outputs**:
  - JSON with detailed metrics by void type
  - PDF with annotated floor plan (color-coded voids)
  - CSV for batch processing
  - Excel report with per-floor breakdown (optional)

### Technology Stack

#### Core Technologies

```yaml
Language: Python 3.9+

Dataset Management:
  - FiftyOne (for FloorPlanCAD dataset)
  - DVC (Data Version Control)

Deep Learning:
  - PyTorch 2.0+
  - Transformers (HuggingFace)
  - Segmentation Models Pytorch
  - timm (PyTorch Image Models)

Computer Vision:
  - OpenCV 4.8+
  - Pillow
  - scikit-image
  - albumentations (augmentation)

OCR:
  - EasyOCR
  - PaddleOCR (for better architectural text)

Document Processing:
  - PyMuPDF (fitz)
  - pdf2image
  - Pillow

Geometry:
  - Shapely
  - scipy

API/Backend:
  - FastAPI
  - Celery (task queue)
  - Redis (caching)

Frontend (Optional):
  - React
  - D3.js (visualizations)

Database:
  - PostgreSQL (metadata)
  - MinIO/S3 (file storage)

DevOps:
  - Docker
  - Kubernetes (production)
  - GitHub Actions (CI/CD)

Monitoring:
  - Prometheus
  - Grafana
  - Sentry (error tracking)
```

#### Hardware Requirements

**Development**:
- GPU: NVIDIA RTX 3090 or better (24GB VRAM)
- CPU: 16+ cores
- RAM: 64GB
- Storage: 1TB SSD

**Production**:
- GPU: A100 or V100 (for inference)
- CPU: 32+ cores
- RAM: 128GB
- Storage: 2TB SSD + object storage

---

## Development Roadmap

### Month 1: Foundation & FloorPlanCAD Integration

#### Week 1: Setup & FloorPlanCAD Download
**Goals**:
- Set up development environment
- Download FloorPlanCAD dataset (15,663 samples)
- Explore dataset structure and annotations
- Implement PDF to image conversion

**Deliverables**:
- [ ] Dev environment configured (GPU, Python, PyTorch)
- [ ] FloorPlanCAD downloaded via FiftyOne
- [ ] Dataset exploration notebook
- [ ] PDF processing pipeline functional
- [ ] 10 test samples from your Mayang Mall

**Tasks**:
```python
# Week 1 Task List
- Install FiftyOne, PyTorch, OpenCV
- Set up NEW Git repository in floor-plan-analyzer/ directory
- Download FloorPlanCAD: 
  dataset = load_from_hub("Voxel51/FloorPlanCAD")
- ⭐ CRITICAL: Validate FloorPlanCAD commercial building coverage:
  * Analyze commercial vs residential split (target: >20% commercial)
  * Inspect elevator, escalator, stair annotations quality
  * Count samples per class
  * Visualize sample annotations
  * DECISION: If >20% commercial → annotate 10-20 plans
               If <20% commercial → plan for 30-50 plans
- Implement PDF → Image conversion for your mall plans
- Implement Phase 1 manual scale input (CLI prompt)
- Create baseline evaluation metrics
```

#### Week 2: Baseline Model Training
**Goals**:
- Convert FloorPlanCAD to PyTorch format
- Train baseline void detection model
- Test on FloorPlanCAD validation set
- Evaluate on 5-10 of your mall plans

**Deliverables**:
- [ ] PyTorch Dataset class for FloorPlanCAD
- [ ] Baseline U-Net model trained
- [ ] 85%+ IoU on elevator/escalator/stair detection
- [ ] Initial test on Mayang Mall plans

**Tasks**:
```python
# Week 2 Task List - DUAL MODEL TRAINING
- Create FloorPlanCADVoidDataset class
- Map void classes: elevator, escalator, stair → void types
- Set up training pipeline:
  * Data augmentation (rotation, flip, scale, brightness, contrast)
  * Dice + Focal loss (0.7/0.3 weighting)
  * AdamW optimizer, cosine annealing scheduler
- ⭐ Train TWO models in parallel:
  * Model 1: U-Net ResNet50 (batch_size=8, target 85-90% IoU)
  * Model 2: U-Net MobileNetV2 (batch_size=16, target 80-85% IoU)
- Train on 80% of FloorPlanCAD (12,530 samples)
- Validate on 20% (3,133 samples)
- Test both models on 5-10 mall samples
- Benchmark inference speed: ResNet50 vs MobileNetV2
- Error analysis: what void types are missing?
```

#### Week 3-4: Custom Void Type Annotation
**Goals**:
- Identify void types NOT in FloorPlanCAD
- Annotate 30-50 mall floor plans
- Establish annotation guidelines
- Calculate ground truth areas

**Deliverables**:
- [ ] 50 mall floor plans collected
- [ ] 30 annotated with custom void types (atrium, shaft, etc.)
- [ ] Annotation guidelines document
- [ ] Ground truth dataset v1.0 (FloorPlanCAD + custom)

**Tasks**:
```python
# Week 3-4 Task List - CONDITIONAL ANNOTATION
- Identify missing void types from error analysis:
  * Atriums (large open spaces)
  * Mechanical shafts
  * Open-to-below areas
  * Light wells
- Set up CVAT or LabelMe for annotation
- ⭐ CONDITIONAL: Based on Week 1 commercial coverage validation:
  * If >20% commercial: Annotate 10-20 mall plans with new void types
  * If <20% commercial: Annotate 30-50 mall plans
- Quality control: 2 reviewers per plan
- Create annotation guidelines document (docs/annotation_guidelines.md)
- Merge annotations with FloorPlanCAD schema
- Create combined dataset split:
  * Train: FloorPlanCAD (12,530) + Custom (8-15 or 25-40)
  * Val: FloorPlanCAD (3,133) + Custom (2-5 or 5-10)
```

### Month 2: Fine-tuning & Optimization

#### Week 5-6: Fine-tune on Combined Dataset
**Goals**:
- Combine FloorPlanCAD + custom annotations
- Fine-tune model on all void types
- Optimize for commercial building layouts
- Achieve 90%+ accuracy

**Deliverables**:
- [ ] Fine-tuned model v1.0 (90% accuracy target)
- [ ] Support for all void types (FloorPlanCAD + custom)
- [ ] Evaluation on held-out mall plans

**Tasks**:
```python
# Week 5-6 Task List - FINE-TUNING + PHASE 2 SCALE DETECTION
- Merge datasets:
  * FloorPlanCAD: 15,663 samples (elevator, escalator, stair)
  * Custom: 10-20 or 30-50 samples (atrium, shaft, open-to-below)
- Rebalance classes (augment underrepresented voids)
- Fine-tune BOTH models with lower learning rate (1e-5)
- Multi-task training:
  * Task 1: FloorPlanCAD classes (high weight)
  * Task 2: Custom void classes (focal loss for rare classes)
- ⭐ Implement Phase 2: Automated Scale Detection
  * OCR-based text extraction (EasyOCR)
  * Pattern matching for "Scale 1:XXX"
  * Scale bar detection (Hough line transform)
  * Confidence scoring + fallback to manual input
- Validate on diverse test set:
  * FloorPlanCAD validation set
  * 10 mall plans (held-out)
- Target metrics:
  * ResNet50 - FloorPlanCAD voids: 90%+ IoU, Custom voids: 85%+ IoU
  * MobileNetV2 - FloorPlanCAD voids: 85%+ IoU, Custom voids: 80%+ IoU
```

#### Week 7-8: Post-Processing & Area Calculation
**Goals**:
- Implement geometric post-processing
- Build area calculation pipeline
- Handle scale detection and conversion
- Generate reports

**Deliverables**:
- [ ] Post-processing pipeline (morphological ops, polygon smoothing)
- [ ] Area calculator with scale detection
- [ ] Report generator (JSON, PDF, CSV)
- [ ] End-to-end pipeline tested

**Tasks**:
```python
# Week 7-8 Task List
- Post-processing module:
  * Remove small artifacts (<0.5 sqm)
  * Merge adjacent regions of same void type
  * Smooth polygon boundaries
  * Handle overlapping instances
- Scale detection:
  * OCR-based text extraction
  * Pattern matching for "Scale 1:XXX"
  * Scale bar detection (fallback)
  * Manual input option
- Area calculation:
  * Pixel counting by void type
  * Scale-based conversion to sqm
  * Validation against known areas
- Report generation:
  * JSON: detailed metrics by floor & void type
  * PDF: annotated floor plan with color-coded voids
  * CSV: batch processing results
- Integration testing on 20 diverse plans
```

### Month 3: Refinement & Edge Cases

#### Week 9-10: Handle Complex Cases
**Goals**:
- Improve handling of irregular shapes
- Better multi-floor plan support
- Handle scanned/low-quality plans

**Deliverables**:
- [ ] Model v2.0 (90% accuracy)
- [ ] Support for scanned plans
- [ ] Multi-page PDF handling

**Tasks**:
- Collect edge cases
- Implement data augmentation
- Retrain with augmented data
- Add preprocessing for scanned plans
- Test on diverse plan types

#### Week 11-12: User Testing & Feedback
**Goals**:
- Internal user testing
- Gather feedback
- Implement improvements

**Deliverables**:
- [ ] User testing report
- [ ] Bug fixes and improvements
- [ ] Updated documentation

**Tasks**:
- Recruit 5-10 internal testers
- Create test plan
- Collect structured feedback
- Prioritize improvements
- Implement top priority fixes

### Month 4: Production Preparation

#### Week 13-14: API Development
**Goals**:
- Build REST API
- Implement batch processing
- Add monitoring and logging

**Deliverables**:
- [ ] FastAPI backend
- [ ] Batch processing system
- [ ] Monitoring dashboard

**Tasks**:
- Design API endpoints
- Implement FastAPI application
- Add Celery for async tasks
- Set up Redis queue
- Implement logging and metrics

#### Week 15-16: Deployment & Documentation
**Goals**:
- Deploy to staging environment
- Complete documentation
- Prepare for production launch

**Deliverables**:
- [ ] Staging deployment
- [ ] Complete documentation
- [ ] Training materials
- [ ] Launch readiness review

**Tasks**:
- Dockerize application
- Set up Kubernetes configs
- Deploy to staging
- Write user documentation
- Create API documentation
- Conduct final testing

---

## Implementation Details

### Core Code Structure

**NOTE**: This is a NEW project structure in `/home/amir/Desktop/floorplan/floor-plan-analyzer/` (separate from existing `casa/CubiCasa5k/`). We are fully committing to FloorPlanCAD approach, not adapting CubiCasa5k code.

```
floor-plan-analyzer/
├── README.md
├── requirements.txt
├── setup.py
├── config/
│   ├── config.yaml
│   └── model_config.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   └── annotations/
├── models/
│   ├── checkpoints/
│   └── configs/
├── src/
│   ├── __init__.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── pdf_processor.py
│   │   ├── image_enhancer.py
│   │   └── scale_detector.py
│   ├── segmentation/
│   │   ├── __init__.py
│   │   ├── sam_wrapper.py
│   │   ├── void_classifier.py
│   │   └── post_processor.py
│   ├── calculation/
│   │   ├── __init__.py
│   │   ├── area_calculator.py
│   │   └── geometry_utils.py
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── routes.py
│   │   └── schemas.py
│   └── utils/
│       ├── __init__.py
│       ├── visualization.py
│       └── report_generator.py
├── tests/
│   ├── test_preprocessing.py
│   ├── test_segmentation.py
│   └── test_calculation.py
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_model_training.ipynb
│   └── 03_evaluation.ipynb
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── inference.py
└── docker/
    ├── Dockerfile
    └── docker-compose.yml
```

### Key Module Specifications

#### 1. PDF Processor Module

```python
# src/preprocessing/pdf_processor.py

class PDFProcessor:
    """
    Converts PDF floor plans to processable images
    """
    
    def __init__(self, dpi: int = 300):
        """
        Args:
            dpi: Resolution for image extraction (default 300)
        """
        self.dpi = dpi
    
    def extract_pages(self, pdf_path: str) -> List[np.ndarray]:
        """
        Extract all pages from PDF as images
        
        Returns:
            List of images as numpy arrays
        """
        pass
    
    def detect_floor_plans(self, images: List[np.ndarray]) -> List[Dict]:
        """
        Identify which images contain floor plans
        
        Returns:
            List of dicts with image and metadata
        """
        pass
```

#### 2. Scale Detector Module

```python
# src/preprocessing/scale_detector.py

class ScaleDetector:
    """
    Detects scale information from floor plans
    TWO-PHASE APPROACH:
    - Phase 1 (Month 1-2): Manual input via CLI/GUI
    - Phase 2 (Month 2+): Automated OCR detection
    """
    
    def __init__(self, mode='manual'):
        self.mode = mode  # 'manual' or 'auto'
        if mode == 'auto':
            self.ocr_reader = easyocr.Reader(['en'])
    
    def detect_scale(self, image: np.ndarray, floor_plan_id: str = None) -> Dict:
        """
        Detect scale from floor plan image
        
        Returns:
            {
                'ratio': '1:400',
                'pixels_per_meter': 125.5,
                'confidence': 0.95,
                'method': 'manual' | 'text' | 'scale_bar' | 'grid'
            }
        """
        if self.mode == 'manual':
            return self.manual_scale_input(floor_plan_id)
        else:
            return self.auto_detect_scale(image)
    
    def manual_scale_input(self, floor_plan_id: str) -> Dict:
        """Phase 1: Prompt user for manual scale input"""
        # CLI/GUI prompt: "Enter scale ratio (e.g., 1:400)"
        pass
    
    def auto_detect_scale(self, image: np.ndarray) -> Dict:
        """Phase 2: Automated scale detection"""
        pass
    
    def extract_scale_text(self, image: np.ndarray) -> Optional[str]:
        """Extract scale from text labels using OCR"""
        pass
    
    def detect_scale_bar(self, image: np.ndarray) -> Optional[float]:
        """Detect and measure scale bar using Hough transform"""
        pass
```

#### 3. Segmentation Module

```python
# src/segmentation/sam_wrapper.py

class FloorPlanSegmenter:
    """
    Segments floor plans using SAM + custom classifier
    """
    
    def __init__(self, sam_checkpoint: str, classifier_checkpoint: str):
        self.sam = load_sam_model(sam_checkpoint)
        self.classifier = load_classifier(classifier_checkpoint)
    
    def segment(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Segment floor plan into regions
        
        Returns:
            {
                'floor_mask': binary mask of floor areas,
                'void_masks': list of void region masks,
                'wall_mask': wall regions,
                'confidence': confidence scores
            }
        """
        pass
```

#### 4. Area Calculator Module

```python
# src/calculation/area_calculator.py

class AreaCalculator:
    """
    Calculates areas from segmentation masks
    """
    
    def calculate_total_area(
        self,
        floor_mask: np.ndarray,
        pixels_per_sqm: float
    ) -> float:
        """Calculate total floor area in square meters"""
        pass
    
    def calculate_void_area(
        self,
        void_masks: List[np.ndarray],
        pixels_per_sqm: float
    ) -> Dict[str, float]:
        """
        Calculate void areas by type
        
        Returns:
            {
                'total_void': 150.5,
                'by_type': {
                    'atrium': 80.0,
                    'elevator': 40.5,
                    'escalator': 30.0
                }
            }
        """
        pass
    
    def calculate_net_area(
        self,
        total_area: float,
        void_area: float
    ) -> float:
        """Calculate net usable area"""
        return total_area - void_area
```

#### 5. API Module

```python
# src/api/main.py

from fastapi import FastAPI, UploadFile, File
from celery import Celery

app = FastAPI()
celery_app = Celery('floor_plan_tasks')

@app.post("/analyze")
async def analyze_floor_plan(
    file: UploadFile = File(...),
    exclude_parking: bool = True
):
    """
    Analyze uploaded floor plan PDF
    
    Returns:
        {
            'job_id': 'uuid',
            'status': 'processing'
        }
    """
    task = process_floor_plan.delay(file, exclude_parking)
    return {'job_id': task.id, 'status': 'processing'}

@app.get("/results/{job_id}")
async def get_results(job_id: str):
    """Get analysis results for job"""
    pass
```

### Model Training Pipeline

#### Training Configuration

```yaml
# config/model_config.yaml

model:
  name: "floor_plan_segmenter"
  architecture: "unet"
  
  # Dual model training
  variants:
    primary:
      backbone: "resnet50"  # Accuracy-focused
      batch_size: 8
      target_iou: 0.85
    secondary:
      backbone: "mobilenet_v2"  # Speed-focused
      batch_size: 16
      target_iou: 0.80
  
  classes:
    - background
    - floor
    - void_atrium
    - void_elevator
    - void_escalator
    - void_shaft
    - wall
    - parking

training:
  epochs: 100
  batch_size: 8
  learning_rate: 0.0001
  optimizer: "adamw"
  scheduler: "cosine"
  
  augmentation:
    - horizontal_flip: 0.5
    - vertical_flip: 0.5
    - rotation: 90
    - brightness: 0.2
    - contrast: 0.2
  
  loss:
    type: "combined"
    dice_weight: 0.7
    focal_weight: 0.3
  
  validation:
    frequency: 5  # epochs
    metric: "mean_iou"
```

#### Training Script

```python
# scripts/train.py

import torch
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp

def train_model(config_path: str):
    # Load config
    config = load_config(config_path)
    
    # Prepare data
    train_dataset = FloorPlanDataset('data/train', augment=True)
    val_dataset = FloorPlanDataset('data/val', augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8)
    
    # Initialize model
    model = smp.Unet(
        encoder_name="resnet50",
        encoder_weights="imagenet",
        classes=8,
        activation=None
    )
    
    # Training loop
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    
    best_iou = 0
    for epoch in range(100):
        train_loss = train_epoch(model, train_loader, optimizer)
        val_loss, val_iou = validate(model, val_loader)
        
        scheduler.step()
        
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), 'models/best_model.pth')
        
        print(f"Epoch {epoch}: Train Loss={train_loss:.4f}, Val IoU={val_iou:.4f}")

if __name__ == "__main__":
    train_model("config/model_config.yaml")
```

---

## Evaluation & Testing

### Evaluation Metrics

#### 1. Segmentation Quality

**Intersection over Union (IoU)**:
```
IoU = (Predicted ∩ Ground Truth) / (Predicted ∪ Ground Truth)
```
- **Target**: >0.90 for floor areas, >0.85 for voids

**Pixel Accuracy**:
```
Accuracy = Correct Pixels / Total Pixels
```
- **Target**: >95%

**F1 Score per Class**:
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
- **Target**: >0.90 for all classes

#### 2. Area Calculation Accuracy

**Mean Absolute Error (MAE)**:
```
MAE = (1/n) × Σ |predicted_area - ground_truth_area|
```
- **Target**: <5 sqm per floor

**Mean Absolute Percentage Error (MAPE)**:
```
MAPE = (1/n) × Σ |(predicted - truth) / truth| × 100%
```
- **Target**: <5%

**R² Score**:
```
R² = 1 - (SS_res / SS_tot)
```
- **Target**: >0.95

#### 3. Scale Detection

**Detection Rate**:
- **Target**: >95% successful detection

**Scale Accuracy**:
- **Target**: 100% correct when detected (verified against ground truth)

### Testing Strategy

#### Unit Tests
```python
# tests/test_area_calculator.py

def test_calculate_area():
    """Test area calculation from known polygon"""
    calculator = AreaCalculator()
    
    # Square of 10x10 meters at 100 pixels per meter
    mask = create_square_mask(1000, 1000)  # 1000x1000 pixels
    pixels_per_sqm = 10000  # (100 pixels/meter)²
    
    area = calculator.calculate_total_area(mask, pixels_per_sqm)
    
    assert abs(area - 100.0) < 0.1  # Should be 100 sqm

def test_void_subtraction():
    """Test that voids are correctly subtracted"""
    # Implementation
    pass
```

#### Integration Tests
```python
# tests/test_integration.py

def test_end_to_end_pipeline():
    """Test complete pipeline on known floor plan"""
    analyzer = FloorPlanAnalyzer()
    
    result = analyzer.process_pdf('tests/fixtures/test_plan.pdf')
    
    assert result['net_area'] == pytest.approx(1250.5, rel=0.05)
    assert result['void_area'] == pytest.approx(120.3, rel=0.05)
```

#### Validation Test Set

**Composition**:
- 50 diverse floor plans NOT used in training
- Stratified by:
  - Building type (commercial, residential, mixed)
  - Complexity (simple, medium, complex)
  - Quality (CAD, scanned, photographed)
  - Scale variation

**Ground Truth**:
- Manually calculated by 2+ experts
- Cross-validated
- Documented with calculations

### Continuous Evaluation

**Automated Testing**:
- Run on every commit (GitHub Actions)
- Nightly evaluation on full test set
- Alert if metrics drop >2%

**A/B Testing** (Post-deployment):
- Compare new model versions
- Track user corrections
- Measure time saved vs. manual calculation

---

## Deployment Strategy

### Infrastructure Architecture

```
┌─────────────────────────────────────────────────┐
│                   Load Balancer                  │
└───────────────────┬─────────────────────────────┘
                    │
        ┌───────────┴───────────┐
        │                       │
┌───────▼──────┐        ┌──────▼───────┐
│  API Server  │        │  API Server  │
│  (FastAPI)   │        │  (FastAPI)   │
└───────┬──────┘        └──────┬───────┘
        │                      │
        └──────────┬───────────┘
                   │
        ┌──────────▼──────────┐
        │   Message Queue     │
        │     (Redis)         │
        └──────────┬──────────┘
                   │
        ┌──────────▼──────────┐
        │  Celery Workers     │
        │  (GPU-enabled)      │
        └──────────┬──────────┘
                   │
        ┌──────────┴──────────┐
        │                     │
┌───────▼──────┐      ┌──────▼───────┐
│  PostgreSQL  │      │  MinIO/S3    │
│  (Metadata)  │      │  (Files)     │
└──────────────┘      └──────────────┘
```

### Deployment Phases

#### Phase 1: Staging (Month 4, Week 1-2)
**Environment**: Internal staging server
- Deploy containerized application
- Limited to internal team (5-10 users)
- Test with real workloads
- Monitor performance and errors

#### Phase 2: Beta (Month 5, Week 1-2)
**Environment**: Production infrastructure, limited access
- Deploy to production with feature flag
- Invite 20-30 beta testers
- Collect feedback and usage metrics
- Fix bugs and optimize

#### Phase 3: Limited Production (Month 5, Week 3-4)
**Environment**: Production, gradual rollout
- Enable for 50% of users
- Monitor closely for issues
- Compare results with manual calculations
- Gather user satisfaction data

#### Phase 4: Full Production (Month 6)
**Environment**: Production, all users
- Full rollout
- Continuous monitoring
- Ongoing improvements

### Docker Configuration

```dockerfile
# docker/Dockerfile

FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# Install Python
RUN apt-get update && apt-get install -y python3.10 python3-pip

# Install dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# Download models
RUN python -c "from segment_anything import sam_model_registry; \
    sam_model_registry['vit_h'](checkpoint='sam_vit_h.pth')"

# Copy application
COPY src/ /app/src/
COPY models/ /app/models/
COPY config/ /app/config/

WORKDIR /app

# Run API server
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Kubernetes Deployment

```yaml
# docker/deployment.yaml

apiVersion: apps/v1
kind: Deployment
metadata:
  name: floor-plan-analyzer
spec:
  replicas: 3
  selector:
    matchLabels:
      app: floor-plan-analyzer
  template:
    metadata:
      labels:
        app: floor-plan-analyzer
    spec:
      containers:
      - name: api
        image: floor-plan-analyzer:latest
        resources:
          requests:
            memory: "8Gi"
            cpu: "4"
            nvidia.com/gpu: 1
          limits:
            memory: "16Gi"
            cpu: "8"
            nvidia.com/gpu: 1
        ports:
        - containerPort: 8000
        env:
        - name: MODEL_PATH
          value: "/app/models"
        - name: REDIS_URL
          value: "redis://redis-service:6379"
```

### Monitoring & Alerting

**Metrics to Track**:
- Request rate (requests/second)
- Response time (p50, p95, p99)
- Error rate (%)
- Model inference time
- Queue depth
- GPU utilization
- Memory usage

**Alerts**:
- Error rate > 5%
- Response time p95 > 5 minutes
- Queue depth > 100
- GPU memory > 90%
- Model accuracy drop > 10%

**Logging**:
- All requests and responses
- Model predictions and confidence
- Errors and exceptions
- User feedback/corrections

---

## Risk Management

### Technical Risks

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| Model accuracy below target | Medium | High | - Start with hybrid approach<br>- Continuous evaluation<br>- Human-in-the-loop option |
| Scale detection failure | Medium | High | - Multiple detection methods<br>- User manual input fallback<br>- Confidence scores |
| Poor performance on scanned plans | High | Medium | - Preprocessing pipeline<br>- Image enhancement<br>- Quality warnings |
| GPU resource constraints | Low | Medium | - Optimize batch size<br>- Model quantization<br>- Queue management |
| Data annotation bottleneck | Medium | Medium | - Semi-automated annotation<br>- Active learning<br>- Outsource if needed |

### Project Risks

| Risk | Probability | Impact | Mitigation |
|------|------------|--------|------------|
| Timeline delays | Medium | Medium | - Agile methodology<br>- MVP-first approach<br>- Buffer time in schedule |
| Insufficient training data | Medium | High | - Multiple data sources<br>- Synthetic data generation<br>- Data augmentation |
| User adoption resistance | Low | High | - Early user involvement<br>- Clear value demonstration<br>- Training and support |
| Scope creep | High | Medium | - Clear requirements doc<br>- Change control process<br>- Prioritization framework |

### Contingency Plans

**If accuracy targets not met**:
1. Implement human-in-the-loop review
2. Focus on high-confidence predictions
3. Provide confidence scores to users
4. Collect more training data
5. Engage ML consulting if needed

**If timeline at risk**:
1. Reduce scope to core features
2. Extend deadline for non-critical features
3. Add resources (developers/annotators)
4. Parallelize workstreams where possible

**If budget exceeded**:
1. Use smaller models (MobileNet vs. ResNet)
2. Reduce GPU resources (queue-based processing)
3. Leverage free/open-source tools
4. Delay non-essential features

---

## Resources & Budget

### Team Requirements

**Core Team**:
- **ML Engineer** (1 FTE): Model development, training, optimization
- **Backend Developer** (1 FTE): API, infrastructure, deployment
- **Data Annotator** (0.5 FTE): Annotation, quality control
- **Project Manager** (0.25 FTE): Coordination, planning

**Optional/Part-time**:
- **Frontend Developer** (0.5 FTE): UI for file upload and results
- **DevOps Engineer** (0.25 FTE): Infrastructure, monitoring
- **Domain Expert** (0.25 FTE): Validation, requirements

### Hardware Budget

| Item | Specification | Quantity | Cost (USD) |
|------|--------------|----------|------------|
| **Development GPU** | RTX 3090 24GB | 1 | $1,500 |
| **Workstation** | 64GB RAM, 16 cores | 1 | $2,000 |
| **Production GPU** | A100 40GB (cloud) | 1 | $500/month |
| **Storage** | 2TB SSD + 10TB object storage | - | $200/month |
| **Total (6 months)** | | | **~$7,700** |

### Software & Services Budget

| Item | Cost (USD) |
|------|------------|
| **Cloud Services** (AWS/GCP) | $800/month × 6 = $4,800 |
| **Annotation Tools** (Roboflow Pro) | $250/month × 3 = $750 |
| **Monitoring** (DataDog/New Relic) | $100/month × 6 = $600 |
| **API Services** (OCR, etc.) | $200/month × 6 = $1,200 |
| **Development Tools** | $500 (one-time) |
| **Total (6 months)** | **~$7,850** |

### Data Acquisition Budget

| Item | Cost (USD) |
|------|------------|
| **FloorPlanCAD dataset** | Free (HuggingFace) |
| **FiftyOne license** | Free (open source) |
| **Supplementary datasets** (RPLAN, CubiCasa5k) | Free |
| **Custom annotation labor** (10-20 plans at $15/plan, scales to 30-50) | $150-$300 (up to $750) |
| **Annotation tool** (CVAT self-hosted or LabelMe) | Free |
| **Quality control** (2 reviewers × 10-20 hours × $30/hr) | $600-$1,200 |
| **Total** | **~$750-$1,500** (up to $1,950 if scale-up needed) |

**Cost Savings**: Using FloorPlanCAD saves approximately $150,000 in annotation costs (15,663 plans × ~$10/plan)

### Total Project Budget (4 months - Accelerated with FloorPlanCAD)

| Category | Cost (USD) |
|----------|------------|
| **Personnel** | $100,000 (2.5 FTE × 4 months) |
| **Hardware** | $7,700 |
| **Software & Services** | $5,200 (4 months vs 6) |
| **Data** | $1,950 |
| **Contingency** (15%) | $17,200 |
| **Total** | **~$132,050** |

**Savings vs. Original Plan**: ~$60,500 (31% reduction)
- Faster timeline: 4 months vs 6 months (2 months savings)
- Less annotation needed: 50 plans vs 500 plans
- Lower cloud costs: Shorter training period
- Pre-trained model: No need to train from scratch

### Open Source Alternative (Minimal Budget)

If budget is constrained, here's a minimal approach:

| Category | Approach | Cost |
|----------|----------|------|
| **Personnel** | 1 ML Engineer (4 months) | $50K |
| **Hardware** | Consumer GPU (RTX 3090) | $1,500 |
| **FloorPlanCAD** | Free from HuggingFace | $0 |
| **Cloud** | Free tier + minimal usage | $300 |
| **Annotation** | In-house (30-50 plans) | $0 |
| **Software** | 100% open source | $0 |
| **Total** | | **~$51,800** |

**Key Advantage**: FloorPlanCAD reduces project cost by 50%+ and timeline by 33%+

---

## Success Criteria

### MVP Success Criteria (End of Month 2)

- [ ] Process 90%+ of floor plans without errors
- [ ] Achieve 85%+ void detection accuracy on FloorPlanCAD classes
- [ ] Achieve 80%+ void detection accuracy on custom void types
- [ ] Calculate areas within 8% error
- [ ] Process one floor plan in <3 minutes
- [ ] Positive feedback from 5+ internal testers

### Production Success Criteria (End of Month 4)

- [ ] Process 95%+ of floor plans without errors
- [ ] Achieve 90%+ void detection accuracy (IoU) on all void types
- [ ] Calculate areas within 5% error (MAPE)
- [ ] Process one floor plan in <2 minutes
- [ ] User satisfaction score >4.0/5.0
- [ ] Reduce manual calculation time by 80%
- [ ] Handle 100+ concurrent users
- [ ] 99.5% uptime

### Business Impact Criteria (12 months post-launch)

- [ ] Process 10,000+ floor plans
- [ ] Save 5,000+ hours of manual work
- [ ] Achieve ROI within 12 months
- [ ] Expand to 3+ building types beyond malls
- [ ] Partner with 5+ architecture firms

---

## Next Steps

### Immediate Actions (Week 1)

1. **Secure approval and budget**
   - Present updated plan to stakeholders (highlighting 31% cost savings with FloorPlanCAD)
   - Get sign-off on 4-month timeline and $132K budget
   - Emphasize $150K savings in annotation costs

2. **Assemble team**
   - Hire/assign ML engineer with PyTorch/segmentation experience
   - Hire/assign backend developer
   - Identify 1 data annotator (only need 50 plans vs 500)

3. **Set up infrastructure**
   - Order GPU hardware (RTX 3090 or A100)
   - Set up cloud accounts (AWS/GCP)
   - Configure development environment (Python 3.9+, PyTorch, FiftyOne)

4. **Download FloorPlanCAD**
   - Install FiftyOne: `pip install fiftyone`
   - Download dataset: `load_from_hub("Voxel51/FloorPlanCAD")`
   - Explore 15,663 pre-annotated samples
   - Identify relevant void classes

### Week 2 Checklist

- [ ] Development environment ready (GPU, Python, PyTorch, FiftyOne)
- [ ] FloorPlanCAD downloaded and explored (15,663 samples)
- [ ] Git repository created with project structure
- [ ] Baseline U-Net model training started
- [ ] 10+ sample floor plans from your mall collected
- [ ] First team meeting completed
- [ ] Annotation tool selected (CVAT/LabelMe/Roboflow)

### Decision Points

**End of Month 1**: Go/No-Go on fine-tuning approach
- **Criteria**: Baseline model on FloorPlanCAD achieves 85%+ accuracy on elevator/escalator/stair detection

**End of Month 2**: Go/No-Go on production development
- **Criteria**: Fine-tuned model achieves 85%+ accuracy on all void types (including custom), positive internal feedback

**End of Month 3**: Go/No-Go on beta release  
- **Criteria**: 90%+ accuracy, stable API, <5 critical bugs, successful tests on 20+ diverse plans

**End of Month 4**: Go/No-Go on full production
- **Criteria**: 90%+ accuracy, <5% error rate, user satisfaction >4.0/5, passes security audit

---

## Appendix

### Glossary

- **Floor Area**: Total area enclosed by building walls
- **Void**: Non-usable space (atriums, shafts, open-to-below)
- **Net Area**: Floor area minus voids and exclusions
- **Scale**: Ratio of drawing to real-world dimensions
- **IoU**: Intersection over Union, segmentation accuracy metric
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error

### References

**Academic Papers**:
- **FloorPlanCAD**: Fan et al. "FloorPlanCAD: A Large-Scale CAD Drawing Dataset for Panoptic Symbol Spotting" (ICCV 2021) - https://arxiv.org/abs/2105.07147
- CubiCasa5k Dataset: https://arxiv.org/abs/1904.01920
- DeepFloorplan: https://arxiv.org/abs/1908.11025
- Segment Anything: https://arxiv.org/abs/2304.02643

**Datasets**:
- **FloorPlanCAD** (Primary): https://huggingface.co/datasets/Voxel51/FloorPlanCAD
- RPLAN (Supplementary): https://www.kaggle.com/datasets/mohamedalqblawi/rplan-pickle-files
- CubiCasa5k: https://github.com/CubiCasa/CubiCasa5k

**Tools & Libraries**:
- FiftyOne (Dataset Management): https://github.com/voxel51/fiftyone
- Segment Anything Model: https://github.com/facebookresearch/segment-anything
- EasyOCR: https://github.com/JaidedAI/EasyOCR
- Segmentation Models Pytorch: https://github.com/qubvel/segmentation_models.pytorch

**Original FloorPlanCAD Project**:
- Project Page: https://floorplancad.github.io/ (Note: Project shut down in 2022)
- GitHub: https://github.com/floorplan-lab/floorplan (archived)

### Contact Information

**Project Lead**: [Name, Email]  
**ML Engineer**: [Name, Email]  
**Stakeholder**: [Name, Email]  

---

## Document Revision History

| Version | Date | Author | Changes |
|---------|------|--------|---------|
| 1.0 | 2024-02-16 | AI Assistant | Initial comprehensive plan |

---

**END OF PLANNING DOCUMENT**