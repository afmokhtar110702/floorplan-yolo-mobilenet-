"""
Evaluation Script for Floor Plan Segmentation Models

Evaluates trained models on validation/test sets and generates detailed reports.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
import yaml
from tqdm import tqdm

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data import FloorPlanCADDataset, get_validation_augmentation
from src.utils.metrics import SegmentationMetrics
from src.utils.visualization import (
    plot_confusion_matrix,
    plot_class_metrics,
    save_prediction_comparison
)


def load_model(checkpoint_path: str, config: dict, device: str = 'cuda'):
    """Load trained model from checkpoint."""
    # Determine model variant from checkpoint path
    if 'resnet50' in checkpoint_path:
        backbone = 'resnet50'
    elif 'mobilenet' in checkpoint_path:
        backbone = 'mobilenet_v2'
    else:
        raise ValueError("Cannot determine model variant from checkpoint path")
    
    print(f"Loading {backbone} model...")
    
    model = smp.Unet(
        encoder_name=backbone,
        encoder_weights=None,  # Load from checkpoint
        in_channels=3,
        classes=config['model']['num_classes'],
        activation=None
    )
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
        print(f"Checkpoint val IoU: {checkpoint.get('val_iou', 'unknown'):.4f}")
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    return model, backbone


def evaluate_model(
    model,
    loader,
    device,
    metrics,
    output_dir: str,
    save_predictions: bool = True,
    max_samples_to_save: int = 20
):
    """Evaluate model and generate predictions."""
    model.eval()
    
    all_predictions = []
    all_targets = []
    saved_count = 0
    
    class_colors = FloorPlanCADDataset.get_class_colors()
    
    with torch.no_grad():
        pbar = tqdm(loader, desc='Evaluating')
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            # Forward pass
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            
            # Update metrics
            metrics.update(preds, masks)
            
            # Save some predictions
            if save_predictions and saved_count < max_samples_to_save:
                for i in range(images.shape[0]):
                    if saved_count >= max_samples_to_save:
                        break
                    
                    # Denormalize image
                    img = images[i].cpu().numpy().transpose(1, 2, 0)
                    img = (img * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]) * 255
                    img = np.clip(img, 0, 255).astype(np.uint8)
                    
                    mask = masks[i].cpu().numpy()
                    pred = preds[i].cpu().numpy()
                    
                    # Save comparison
                    save_path = os.path.join(output_dir, 'predictions', f'sample_{saved_count:03d}.png')
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    save_prediction_comparison(img, mask, pred, save_path, class_colors)
                    
                    saved_count += 1
    
    return metrics.compute()


def generate_report(
    results: dict,
    model_name: str,
    output_dir: str,
    config: dict
):
    """Generate evaluation report with plots and JSON."""
    print(f"\n{'='*60}")
    print(f"EVALUATION RESULTS - {model_name}")
    print(f"{'='*60}")
    
    # Print metrics
    print(f"\nOverall Metrics:")
    print(f"  Mean IoU:        {results['mean_iou']:.4f}")
    print(f"  Mean Dice:       {results['mean_dice']:.4f}")
    print(f"  Mean F1:         {results['mean_f1']:.4f}")
    print(f"  Pixel Accuracy:  {results['pixel_accuracy']:.4f}")
    
    print(f"\nPer-Class Metrics:")
    for class_name, metrics in results['per_class'].items():
        print(f"  {class_name:20s} - IoU: {metrics['iou']:.4f}, Dice: {metrics['dice']:.4f}, F1: {metrics['f1']:.4f}")
    
    # Plot confusion matrix
    cm = results['confusion_matrix']
    class_names = list(results['per_class'].keys())
    
    fig = plot_confusion_matrix(cm, class_names, normalize=True)
    fig.savefig(os.path.join(output_dir, f'{model_name}_confusion_matrix.png'), dpi=150)
    plt.close(fig)
    
    # Plot per-class metrics
    fig = plot_class_metrics(results['per_class'], metric_name='iou')
    fig.savefig(os.path.join(output_dir, f'{model_name}_class_iou.png'), dpi=150)
    plt.close(fig)
    
    # Save JSON report
    # Convert numpy types to Python types for JSON serialization
    json_results = {
        'model': model_name,
        'mean_iou': float(results['mean_iou']),
        'mean_dice': float(results['mean_dice']),
        'mean_f1': float(results['mean_f1']),
        'pixel_accuracy': float(results['pixel_accuracy']),
        'per_class': {
            name: {k: float(v) for k, v in metrics.items()}
            for name, metrics in results['per_class'].items()
        }
    }
    
    with open(os.path.join(output_dir, f'{model_name}_results.json'), 'w') as f:
        json.dump(json_results, f, indent=2)
    
    print(f"\nReports saved to: {output_dir}")
    print(f"{'='*60}\n")
    
    return json_results


def main():
    parser = argparse.ArgumentParser(description='Evaluate floor plan segmentation model')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--config', type=str, default='config/model_config.yaml',
                        help='Path to config file')
    parser.add_argument('--output', type=str, default='results',
                        help='Output directory for results')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val', 'test'],
                        help='Dataset split to evaluate on')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    parser.add_argument('--save-predictions', action='store_true',
                        help='Save prediction visualizations')
    parser.add_argument('--max-samples', type=int, default=20,
                        help='Maximum number of prediction samples to save')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Check device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    
    print(f"Using device: {args.device}")
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Load model
    model, model_name = load_model(args.checkpoint, config, args.device)
    
    # Load dataset
    print(f"Loading {args.split} dataset...")
    val_transform = get_validation_augmentation()
    dataset = FloorPlanCADDataset(split=args.split, transform=val_transform)
    
    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Initialize metrics
    class_names = FloorPlanCADDataset.get_class_names()
    metrics = SegmentationMetrics(config['model']['num_classes'], class_names)
    
    # Evaluate
    print("\nEvaluating model...")
    results = evaluate_model(
        model,
        loader,
        args.device,
        metrics,
        args.output,
        save_predictions=args.save_predictions,
        max_samples_to_save=args.max_samples
    )
    
    # Generate report
    generate_report(results, model_name, args.output, config)
    
    # Check if target achieved
    if 'resnet50' in model_name:
        target = config['model']['variants']['primary']['target_iou']
    else:
        target = config['model']['variants']['secondary']['target_iou']
    
    if results['mean_iou'] >= target:
        print(f"✓ Model achieves target IoU: {results['mean_iou']:.4f} >= {target:.2f}")
    else:
        print(f"✗ Model below target IoU: {results['mean_iou']:.4f} < {target:.2f}")


if __name__ == "__main__":
    main()
