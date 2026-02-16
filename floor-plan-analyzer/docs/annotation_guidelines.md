# Custom Void Type Annotation Guidelines

## Overview

This document provides guidelines for annotating custom void types in mall floor plans that are **not present** in the FloorPlanCAD dataset.

## FloorPlanCAD Pre-labeled Classes (No Annotation Needed)

The following void types are already annotated in FloorPlanCAD:
- ✅ **Elevator** - Elevator shafts
- ✅ **Escalator** - Escalator voids
- ✅ **Stair** - Stairwells
- ✅ **Parking** - Parking areas

**You do NOT need to annotate these classes** in custom floor plans.

## Custom Void Classes (Require Annotation)

### 1. Atrium
**Definition**: Large multi-floor open spaces, typically with skylights or multiple-story heights.

**Characteristics**:
- Spans multiple floors vertically
- Often located in central areas of malls
- Usually rectangular or irregular polygonal shape
- May have railings or barriers visible on floor plans
- Creates visual and circulation connectivity between floors

**Examples**:
- Central mall courtyards
- Multi-story lobbies
- Indoor gardens with open ceilings

**Annotation Tips**:
- Trace the perimeter at the floor level being annotated
- Include the entire open area
- Exclude structural columns if clearly visible

**Color Code**: Magenta (#FF00FF)

---

### 2. Mechanical Shaft
**Definition**: Vertical shafts for HVAC, plumbing, electrical, or other building systems.

**Characteristics**:
- Small to medium rectangular areas
- Often grouped near service cores
- Typically 2-10 sqm per shaft
- May be labeled "MS", "ES", "HVAC", or "SHAFT"
- Often hidden from public view

**Examples**:
- HVAC ducts
- Electrical risers
- Plumbing chases
- Utility closets spanning multiple floors

**Annotation Tips**:
- Trace precisely - accuracy important for small features
- Include all mechanical spaces in the shaft footprint
- Check for labels like "MECHANICAL" or "SERVICE"

**Color Code**: Cyan (#00FFFF)

---

### 3. Open-to-Below
**Definition**: Architectural voids where a floor is intentionally left open, creating visibility to the floor below.

**Characteristics**:
- Often marked with dashed lines or "OPEN TO BELOW" label
- Common near escalators or architectural features
- Irregular shapes following design intent
- Typically has safety railings (not part of void)

**Examples**:
- Decorative openings
- View corridors between floors
- Feature spaces for dramatic lighting

**Annotation Tips**:
- Look for dashed boundary lines
- Check architectural notes for "OPEN TO BELOW"
- Exclude railings, include only the open area

**Color Code**: Purple (#800080)

---

### 4. Light Well
**Definition**: Vertical shafts designed to bring natural or artificial light to multiple floors.

**Characteristics**:
- Usually narrow and elongated (rectangular)
- May have skylights at the top
- Often located at building perimeter or interior courtyards
- 1-5 sqm typical size

**Examples**:
- Narrow interior courtyards
- Skylighted shafts
- Vertical light channels in center cores

**Annotation Tips**:
- Trace the opening precisely
- Include only the void, not surrounding walls
- Check if labeled "LIGHT WELL" or "SKYLIGHT"

**Color Code**: Orange (#FFA500)

---

## Annotation Workflow

### Phase 1: Preparation (5 min per plan)
1. Open floor plan in CVAT or LabelMe
2. Review for FloorPlanCAD classes (elevator, escalator, stair) - **skip these**
3. Identify custom void types using architectural symbols and labels
4. Note any ambiguous areas for review

### Phase 2: Annotation (15-20 min per plan)
1. **Atrium**: Annotate large multi-floor openings first
2. **Mechanical Shaft**: Find service cores, trace all mechanical rooms
3. **Open-to-Below**: Look for dashed lines and labels
4. **Light Well**: Identify skylights and light shafts

**Tools**:
- **CVAT**: Recommended for polygon annotation
  - Create polygons with 4+ points
  - Use "Polygon" tool, not "Rectangle"
  - Assign class label before saving
- **LabelMe**: Alternative, simpler interface
  - Polygon tool with point-by-point tracing

### Phase 3: Quality Control (5 min per plan)
1. Visual inspection: Do all voids make sense?
2. Completeness check: Any missed voids?
3. Class verification: Correct labels assigned?
4. Edge accuracy: Boundaries traced precisely?

**QC Checklist**:
- [ ] All atriums >20 sqm annotated
- [ ] Mechanical shafts near service cores annotated
- [ ] Open-to-below areas with dashed lines annotated
- [ ] Light wells with skylights annotated
- [ ] No overlap between void classes
- [ ] No duplicate annotations

---

## Annotation Format

### COCO JSON Format (Preferred)
```json
{
  "images": [...],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 6,  # atrium
      "segmentation": [[x1, y1, x2, y2, x3, y3, ...]],
      "area": 125.5,
      "bbox": [x, y, width, height],
      "iscrowd": 0
    }
  ],
  "categories": [
    {"id": 6, "name": "atrium", "supercategory": "void"},
    {"id": 7, "name": "mechanical_shaft", "supercategory": "void"},
    {"id": 8, "name": "open_to_below", "supercategory": "void"},
    {"id": 9, "name": "light_well", "supercategory": "void"}
  ]
}
```

### Class ID Mapping
| Class | ID | Color |
|-------|----|----|
| background | 0 | Black |
| floor | 1 | White |
| elevator | 2 | Red (FloorPlanCAD) |
| escalator | 3 | Green (FloorPlanCAD) |
| stair | 4 | Blue (FloorPlanCAD) |
| parking | 5 | Yellow (FloorPlanCAD) |
| **atrium** | 6 | Magenta |
| **mechanical_shaft** | 7 | Cyan |
| **open_to_below** | 8 | Purple |
| **light_well** | 9 | Orange |

---

## Common Mistakes to Avoid

### ❌ Incorrect
- Annotating elevators, escalators, stairs (already in FloorPlanCAD)
- Including structural columns in void areas
- Tracing walls instead of void openings
- Missing small mechanical shafts
- Overlapping annotations between classes

### ✅ Correct
- Only annotate custom void types (atrium, shaft, open-to-below, light_well)
- Trace precise void boundaries
- Exclude structural elements unless part of void
- Check all service cores for mechanical shafts
- Ensure one class per void region

---

## Annotation Targets

### Conditional Approach (Based on Week 1 Validation)

**If FloorPlanCAD commercial coverage >20%**:
- Annotate **10-20 mall floor plans**
- Focus on diversity: different mall types, sizes, complexities
- Estimated time: 3-5 hours total (20 min per plan)

**If FloorPlanCAD commercial coverage <20%**:
- Annotate **30-50 mall floor plans**
- Broader coverage needed for model generalization
- Estimated time: 8-12 hours total (20 min per plan)

### Plan Selection Criteria
1. **Diversity**: Different mall sizes (small, medium, large)
2. **Complexity**: Mix of simple and complex layouts
3. **Void types**: Ensure all 4 custom void types represented
4. **Quality**: Clear, high-resolution plans preferred
5. **Representativeness**: Typical mall configurations

---

## Quality Metrics

### Target Metrics
- **Inter-annotator Agreement**: >95% IoU
- **Annotation Time**: 15-20 min per plan (average)
- **Completeness**: 100% of visible voids annotated
- **Accuracy**: <5% error in void boundary tracing

### Review Process
1. **Self-review**: Annotator checks own work before submission
2. **Peer review**: Second annotator reviews 20% of annotations
3. **Expert review**: Project lead reviews all discrepancies
4. **Iteration**: Corrections and re-annotation as needed

---

## Tools Setup

### CVAT (Recommended)
```bash
# Docker installation
docker run -d -p 8080:8080 --name cvat cvat/server:latest

# Access at http://localhost:8080
# Create project: "Floor Plan Void Annotation"
# Add classes: atrium, mechanical_shaft, open_to_below, light_well
# Upload floor plans
# Annotate using polygon tool
# Export in COCO format
```

### LabelMe (Alternative)
```bash
# Python installation
pip install labelme

# Launch
labelme /path/to/floor/plans

# Create labels: atrium, mechanical_shaft, open_to_below, light_well
# Annotate using polygon tool
# Save as JSON
# Convert to COCO format with provided script
```

---

## Export and Integration

### After Annotation
1. Export annotations in COCO JSON format
2. Save to `data/annotations/custom_voids.json`
3. Run validation script: `python scripts/validate_annotations.py`
4. Merge with FloorPlanCAD dataset
5. Re-split train/val sets (80/20)
6. Begin fine-tuning with Week 3-4 pipeline

---

## Contact

**Questions?** Contact project lead for clarification on ambiguous cases.

**Issues?** Report annotation tool bugs or dataset problems immediately.

---

**Last Updated**: February 16, 2026  
**Version**: 1.0
