"""
YOLOv8 Training Script for FloorPlanCAD Architecture Dataset
Dataset: https://www.kaggle.com/datasets/samirshabani/architecture

This script trains YOLOv8 for detecting architectural elements in floor plans:
- 28 classes: doors, windows, stairs, furniture, appliances, etc.
- Object detection format (bounding boxes)

Usage:
    python train_yolov8_floorplan.py

Author: AI Assistant
Date: 2024-02-16
"""

import os
import sys
from pathlib import Path
import yaml
import shutil
import zipfile
from ultralytics import YOLO
import torch

# ==================== CONFIGURATION ====================

CONFIG = {
    # Dataset info
    'kaggle_dataset': 'samirshabani/architecture',
    'dataset_name': 'FloorPlanCAD_YOLOv8',
    
    # Paths
    'download_dir': './dataset_download',
    'dataset_root': './FloorPlanCAD_YOLOv8_Full',
    'output_dir': './runs/detect',
    
    # Model selection
    'model_size': 'yolov8m',  # Options: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x
    # yolov8n: Fastest, least accurate (3.2M params)
    # yolov8s: Small (11.2M params)
    # yolov8m: Medium (25.9M params) - RECOMMENDED for floor plans
    # yolov8l: Large (43.7M params)
    # yolov8x: Extra large (68.2M params)
    
    # Training hyperparameters
    'epochs': 150,
    'batch_size': 16,
    'img_size': 640,
    'patience': 30,  # Early stopping patience
    'workers': 8,
    'device': 0,  # GPU device, 'cpu' for CPU training
    
    # Augmentation
    'augment': True,
    'hsv_h': 0.015,  # HSV-Hue augmentation
    'hsv_s': 0.7,    # HSV-Saturation
    'hsv_v': 0.4,    # HSV-Value
    'degrees': 90.0,  # Rotation (important for floor plans)
    'translate': 0.1,
    'scale': 0.5,
    'shear': 0.0,
    'flipud': 0.5,   # Vertical flip
    'fliplr': 0.5,   # Horizontal flip
    'mosaic': 1.0,
    
    # Training options
    'pretrained': True,  # Use COCO pretrained weights
    'optimizer': 'auto',  # auto, SGD, Adam, AdamW
    'lr0': 0.01,     # Initial learning rate
    'lrf': 0.01,     # Final learning rate (lr0 * lrf)
    'momentum': 0.937,
    'weight_decay': 0.0005,
    'warmup_epochs': 3.0,
    'cos_lr': True,  # Use cosine learning rate scheduler
    
    # Validation
    'val': True,
    'save_period': 10,  # Save checkpoint every N epochs
    
    # Classes (28 classes from FloorPlanCAD)
    'num_classes': 28,
    'class_names': [
        'single door',
        'double door',
        'sliding door',
        'window',
        'bay window',
        'blind window',
        'opening symbol',
        'stair',
        'gas stove',
        'refrigerator',
        'washing machine',
        'sofa',
        'bed',
        'chair',
        'table',
        'bedside cupboard',
        'TV cabinet',
        'half-height cabinet',
        'high cabinet',
        'wardrobe',
        'sink',
        'bath',
        'bath tub',
        'squat toilet',
        'urinal',
        'toilet',
        'elevator',
        'escalator'
    ]
}

# ==================== UTILITY FUNCTIONS ====================

def check_gpu():
    """Check GPU availability"""
    print("\n" + "=" * 60)
    print("CHECKING GPU AVAILABILITY")
    print("=" * 60)
    
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"✓ GPU available: {gpu_count} device(s)")
        for i in range(gpu_count):
            print(f"  - Device {i}: {torch.cuda.get_device_name(i)}")
            print(f"    Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
    else:
        print("⚠ No GPU available, training on CPU (will be slow)")
        CONFIG['device'] = 'cpu'
        CONFIG['batch_size'] = 4  # Reduce batch size for CPU

def install_requirements():
    """Install required packages"""
    print("\n" + "=" * 60)
    print("INSTALLING REQUIREMENTS")
    print("=" * 60)
    
    packages = [
        'ultralytics',
        'kaggle',
        'opencv-python',
        'pillow',
        'pyyaml',
        'matplotlib',
        'seaborn'
    ]
    
    for package in packages:
        print(f"Installing {package}...")
        os.system(f'pip install -q {package}')
    
    print("✓ All requirements installed!")

# ==================== DATASET DOWNLOAD ====================

def setup_kaggle():
    """Setup Kaggle API credentials"""
    print("\n" + "=" * 60)
    print("STEP 1: KAGGLE SETUP")
    print("=" * 60)
    
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_json = kaggle_dir / 'kaggle.json'
    
    if not kaggle_json.exists():
        print("\n⚠️  Kaggle credentials not found!")
        print("\nTo download the dataset automatically:")
        print("1. Go to https://www.kaggle.com/settings/account")
        print("2. Click 'Create New API Token'")
        print("3. Move kaggle.json to ~/.kaggle/")
        print("4. Run: chmod 600 ~/.kaggle/kaggle.json")
        print("\nOR download manually from:")
        print(f"https://www.kaggle.com/datasets/{CONFIG['kaggle_dataset']}")
        print(f"Extract to: {CONFIG['dataset_root']}/")
        
        response = input("\nHave you already downloaded the dataset manually? (y/n): ")
        return response.lower() == 'y'
    
    print("✓ Kaggle credentials found!")
    return True

def download_from_kaggle():
    """Download dataset from Kaggle"""
    print("\n" + "=" * 60)
    print("STEP 2: DOWNLOADING DATASET")
    print("=" * 60)
    
    download_dir = Path(CONFIG['download_dir'])
    download_dir.mkdir(exist_ok=True)
    
    print(f"Downloading {CONFIG['kaggle_dataset']}...")
    print("This may take several minutes...")
    
    cmd = f"kaggle datasets download -d {CONFIG['kaggle_dataset']} -p {download_dir} --unzip"
    result = os.system(cmd)
    
    if result != 0:
        print("\n✗ Download failed!")
        print("Please download manually and extract to the dataset_root directory.")
        return False
    
    print("✓ Dataset downloaded successfully!")
    return True

def verify_dataset_structure():
    """Verify dataset structure is correct"""
    print("\n" + "=" * 60)
    print("STEP 3: VERIFYING DATASET STRUCTURE")
    print("=" * 60)
    
    dataset_root = Path(CONFIG['dataset_root'])
    
    if not dataset_root.exists():
        print(f"✗ Dataset root not found: {dataset_root}")
        print("\nPlease ensure the dataset is extracted to the correct location.")
        return False
    
    # Check for data.yaml
    data_yaml = dataset_root / 'data.yaml'
    if not data_yaml.exists():
        print(f"✗ data.yaml not found in {dataset_root}")
        return False
    
    # Check for images folder
    images_dir = dataset_root / 'images'
    if not images_dir.exists():
        print(f"✗ images folder not found in {dataset_root}")
        return False
    
    # Check for labels folder
    labels_dir = dataset_root / 'labels'
    if not labels_dir.exists():
        print(f"✗ labels folder not found in {dataset_root}")
        return False
    
    # Count files
    image_files = list(images_dir.glob('*.png')) + list(images_dir.glob('*.jpg'))
    label_files = list(labels_dir.glob('*.txt'))
    
    print(f"\n✓ Dataset structure verified!")
    print(f"  - Images: {len(image_files)}")
    print(f"  - Labels: {len(label_files)}")
    print(f"  - Classes: {CONFIG['num_classes']}")
    
    # Read and display data.yaml
    with open(data_yaml, 'r') as f:
        data_config = yaml.safe_load(f)
    
    print(f"\nDataset configuration:")
    print(f"  - Train path: {data_config.get('train', 'Not specified')}")
    print(f"  - Val path: {data_config.get('val', 'Not specified')}")
    print(f"  - Number of classes: {data_config.get('nc', 'Not specified')}")
    
    return True

# ==================== TRAINING ====================

def create_custom_data_yaml():
    """Create or update data.yaml for training"""
    print("\n" + "=" * 60)
    print("STEP 4: PREPARING DATA CONFIGURATION")
    print("=" * 60)
    
    dataset_root = Path(CONFIG['dataset_root']).absolute()
    
    data_yaml_content = {
        'path': str(dataset_root),
        'train': 'images',
        'val': 'images',  # If no separate val set
        'nc': CONFIG['num_classes'],
        'names': CONFIG['class_names']
    }
    
    # Save updated data.yaml
    data_yaml_path = dataset_root / 'data.yaml'
    with open(data_yaml_path, 'w') as f:
        yaml.dump(data_yaml_content, f, default_flow_style=False)
    
    print(f"✓ Data configuration saved to: {data_yaml_path}")
    return str(data_yaml_path)

def train_model(data_yaml_path):
    """Train YOLOv8 model"""
    print("\n" + "=" * 60)
    print("STEP 5: TRAINING YOLOV8 MODEL")
    print("=" * 60)
    
    print(f"\nModel: {CONFIG['model_size']}")
    print(f"Epochs: {CONFIG['epochs']}")
    print(f"Batch size: {CONFIG['batch_size']}")
    print(f"Image size: {CONFIG['img_size']}")
    print(f"Device: {CONFIG['device']}")
    print(f"Pretrained: {CONFIG['pretrained']}")
    
    # Initialize model
    model = YOLO(f"{CONFIG['model_size']}.pt" if CONFIG['pretrained'] else f"{CONFIG['model_size']}.yaml")
    
    # Train the model
    results = model.train(
        data=data_yaml_path,
        epochs=CONFIG['epochs'],
        batch=CONFIG['batch_size'],
        imgsz=CONFIG['img_size'],
        patience=CONFIG['patience'],
        workers=CONFIG['workers'],
        device=CONFIG['device'],
        
        # Augmentation
        augment=CONFIG['augment'],
        hsv_h=CONFIG['hsv_h'],
        hsv_s=CONFIG['hsv_s'],
        hsv_v=CONFIG['hsv_v'],
        degrees=CONFIG['degrees'],
        translate=CONFIG['translate'],
        scale=CONFIG['scale'],
        shear=CONFIG['shear'],
        flipud=CONFIG['flipud'],
        fliplr=CONFIG['fliplr'],
        mosaic=CONFIG['mosaic'],
        
        # Training options
        optimizer=CONFIG['optimizer'],
        lr0=CONFIG['lr0'],
        lrf=CONFIG['lrf'],
        momentum=CONFIG['momentum'],
        weight_decay=CONFIG['weight_decay'],
        warmup_epochs=CONFIG['warmup_epochs'],
        cos_lr=CONFIG['cos_lr'],
        
        # Validation
        val=CONFIG['val'],
        save_period=CONFIG['save_period'],
        
        # Project settings
        project=CONFIG['output_dir'],
        name='floorplan_detection',
        exist_ok=True,
        pretrained=CONFIG['pretrained'],
        verbose=True
    )
    
    print("\n✓ Training completed!")
    return model, results

# ==================== EVALUATION ====================

def evaluate_model(model):
    """Evaluate the trained model"""
    print("\n" + "=" * 60)
    print("STEP 6: EVALUATING MODEL")
    print("=" * 60)
    
    # Validate on validation set
    metrics = model.val()
    
    print(f"\nValidation Results:")
    print(f"  - mAP50: {metrics.box.map50:.4f}")
    print(f"  - mAP50-95: {metrics.box.map:.4f}")
    print(f"  - Precision: {metrics.box.mp:.4f}")
    print(f"  - Recall: {metrics.box.mr:.4f}")
    
    return metrics

def export_model(model):
    """Export model to various formats"""
    print("\n" + "=" * 60)
    print("STEP 7: EXPORTING MODEL")
    print("=" * 60)
    
    # Export to ONNX format (for deployment)
    try:
        model.export(format='onnx')
        print("✓ Model exported to ONNX format")
    except Exception as e:
        print(f"⚠ ONNX export failed: {e}")
    
    # Export to TorchScript
    try:
        model.export(format='torchscript')
        print("✓ Model exported to TorchScript format")
    except Exception as e:
        print(f"⚠ TorchScript export failed: {e}")
    
    print("\nModel files saved in:", CONFIG['output_dir'])

# ==================== TEST INFERENCE ====================

def test_inference(model, image_path=None):
    """Run test inference on a sample image"""
    print("\n" + "=" * 60)
    print("STEP 8: TEST INFERENCE")
    print("=" * 60)
    
    dataset_root = Path(CONFIG['dataset_root'])
    
    if image_path is None:
        # Find first image in dataset
        images_dir = dataset_root / 'images'
        image_files = list(images_dir.glob('*.png')) + list(images_dir.glob('*.jpg'))
        
        if not image_files:
            print("⚠ No images found for testing")
            return
        
        image_path = image_files[0]
    
    print(f"Testing on: {image_path}")
    
    # Run inference
    results = model(image_path)
    
    # Process results
    for r in results:
        print(f"\nDetected {len(r.boxes)} objects:")
        for box in r.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = CONFIG['class_names'][class_id]
            print(f"  - {class_name}: {confidence:.2f}")
        
        # Save visualization
        output_path = Path(CONFIG['output_dir']) / 'floorplan_detection' / 'test_prediction.jpg'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        r.save(str(output_path))
        print(f"\n✓ Visualization saved to: {output_path}")

# ==================== MAIN EXECUTION ====================

def main():
    """Main execution function"""
    print("\n" + "=" * 60)
    print("YOLOV8 FLOORPLAN TRAINING PIPELINE")
    print("=" * 60)
    print(f"Dataset: FloorPlanCAD Architecture")
    print(f"Classes: {CONFIG['num_classes']}")
    print(f"Model: {CONFIG['model_size']}")
    print("=" * 60)
    
    try:
        # Step 0: Install requirements
        install_requirements()
        
        # Check GPU
        check_gpu()
        
        # Step 1: Setup Kaggle (optional if already downloaded)
        if not Path(CONFIG['dataset_root']).exists():
            if setup_kaggle():
                if not download_from_kaggle():
                    print("\n⚠ Please download dataset manually and run again")
                    return
        
        # Step 2: Verify dataset
        if not verify_dataset_structure():
            print("\n✗ Dataset verification failed")
            return
        
        # Step 3: Prepare data configuration
        data_yaml_path = create_custom_data_yaml()
        
        # Step 4: Train model
        model, results = train_model(data_yaml_path)
        
        # Step 5: Evaluate
        metrics = evaluate_model(model)
        
        # Step 6: Export model
        export_model(model)
        
        # Step 7: Test inference
        test_inference(model)
        
        print("\n" + "=" * 60)
        print("✓ PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print(f"\nTrained model saved in: {CONFIG['output_dir']}/floorplan_detection")
        print(f"Best weights: {CONFIG['output_dir']}/floorplan_detection/weights/best.pt")
        print(f"Last weights: {CONFIG['output_dir']}/floorplan_detection/weights/last.pt")
        
        print("\n" + "=" * 60)
        print("NEXT STEPS:")
        print("=" * 60)
        print("1. Check training results in runs/detect/floorplan_detection/")
        print("2. View metrics: results.png, confusion_matrix.png")
        print("3. Test on your own images:")
        print("   from ultralytics import YOLO")
        print("   model = YOLO('runs/detect/floorplan_detection/weights/best.pt')")
        print("   results = model('your_floor_plan.png')")
        print("4. Deploy using ONNX format for production")
        
    except KeyboardInterrupt:
        print("\n\n⚠ Training interrupted by user")
    except Exception as e:
        print(f"\n✗ Error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()