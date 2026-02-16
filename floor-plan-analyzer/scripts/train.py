"""
Training Script for Dual-Model Floor Plan Segmentation

Trains both U-Net ResNet50 (accuracy) and U-Net MobileNetV2 (speed) models.
"""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import segmentation_models_pytorch as smp
import yaml
from tqdm import tqdm

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data import FloorPlanCADDataset, get_training_augmentation, get_validation_augmentation
from src.utils.metrics import SegmentationMetrics


class CombinedLoss(nn.Module):
    """Combined Dice + Focal Loss."""
    
    def __init__(self, dice_weight=0.7, focal_weight=0.3, alpha=0.25, gamma=2.0):
        super().__init__()
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        """
        Args:
            pred: Logits (B, C, H, W)
            target: Ground truth (B, H, W) with class IDs
        """
        # Dice loss
        dice_loss = self.dice_loss(pred, target)
        
        # Focal loss
        focal_loss = self.focal_loss(pred, target)
        
        return self.dice_weight * dice_loss + self.focal_weight * focal_loss
    
    def dice_loss(self, pred, target):
        """Dice loss."""
        pred_soft = F.softmax(pred, dim=1)
        target_one_hot = F.one_hot(target, num_classes=pred.shape[1]).permute(0, 3, 1, 2).float()
        
        intersection = (pred_soft * target_one_hot).sum(dim=(2, 3))
        union = pred_soft.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
        
        dice = (2.0 * intersection + 1e-7) / (union + 1e-7)
        return 1.0 - dice.mean()
    
    def focal_loss(self, pred, target):
        """Focal loss."""
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        p_t = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - p_t) ** self.gamma * ce_loss
        return focal_loss.mean()


def train_epoch(model, loader, criterion, optimizer, device, scaler=None):
    """Train for one epoch."""
    model.train()
    total_loss = 0
    
    pbar = tqdm(loader, desc='Training')
    for batch in pbar:
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        
        optimizer.zero_grad()
        
        # Mixed precision training
        if scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, masks)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': loss.item()})
    
    return total_loss / len(loader)


def validate(model, loader, criterion, device, metrics):
    """Validate model."""
    model.eval()
    total_loss = 0
    metrics.reset()
    
    with torch.no_grad():
        pbar = tqdm(loader, desc='Validation')
        for batch in pbar:
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            total_loss += loss.item()
            
            # Update metrics
            preds = outputs.argmax(dim=1)
            metrics.update(preds, masks)
            
            pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(loader)
    metrics_dict = metrics.compute()
    
    return avg_loss, metrics_dict


def train_model(
    model_name: str,
    config: dict,
    output_dir: str,
    device: str = 'cuda'
):
    """
    Train a single model variant.
    
    Args:
        model_name: 'resnet50' or 'mobilenet_v2'
        config: Configuration dictionary
        output_dir: Output directory for checkpoints
        device: 'cuda' or 'cpu'
    """
    print(f"\n{'='*60}")
    print(f"Training {model_name} model")
    print(f"{'='*60}\n")
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_dir = os.path.join(output_dir, f"{model_name}_{timestamp}")
    os.makedirs(model_dir, exist_ok=True)
    
    # TensorBoard
    writer = SummaryWriter(os.path.join(model_dir, 'logs'))
    
    # Get model config
    model_cfg = config['model']['variants']['primary' if model_name == 'resnet50' else 'secondary']
    train_cfg = config['training']
    
    # Initialize model
    print(f"Initializing U-Net with {model_cfg['backbone']} encoder...")
    model = smp.Unet(
        encoder_name=model_cfg['backbone'],
        encoder_weights=model_cfg['encoder_weights'],
        in_channels=model_cfg['in_channels'],
        classes=config['model']['num_classes'],
        activation=None  # Will apply softmax in loss
    )
    model = model.to(device)
    
    # Data loaders
    print("Loading datasets...")
    train_transform = get_training_augmentation()
    val_transform = get_validation_augmentation()
    
    train_dataset = FloorPlanCADDataset(split='train', transform=train_transform)
    val_dataset = FloorPlanCADDataset(split='val', transform=val_transform)
    
    batch_size = train_cfg['batch_size'][model_name]
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=train_cfg['num_workers'],
        pin_memory=train_cfg['pin_memory'],
        persistent_workers=train_cfg['persistent_workers']
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=train_cfg['num_workers'],
        pin_memory=train_cfg['pin_memory'],
        persistent_workers=train_cfg['persistent_workers']
    )
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Batch size: {batch_size}")
    
    # Loss, optimizer, scheduler
    criterion = CombinedLoss(
        dice_weight=train_cfg['loss']['dice_weight'],
        focal_weight=train_cfg['loss']['focal_weight']
    )
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg['optimizer']['lr'],
        weight_decay=train_cfg['optimizer']['weight_decay'],
        betas=train_cfg['optimizer']['betas']
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=train_cfg['scheduler']['T_max'],
        eta_min=train_cfg['scheduler']['eta_min']
    )
    
    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if config['mixed_precision']['enabled'] else None
    
    # Metrics
    class_names = FloorPlanCADDataset.get_class_names()
    metrics = SegmentationMetrics(config['model']['num_classes'], class_names)
    
    # Training loop
    best_iou = 0.0
    patience_counter = 0
    
    print(f"\nStarting training for {train_cfg['epochs']} epochs...")
    
    for epoch in range(1, train_cfg['epochs'] + 1):
        print(f"\nEpoch {epoch}/{train_cfg['epochs']}")
        
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, scaler)
        
        # Validate every N epochs
        if epoch % config['validation']['frequency'] == 0:
            val_loss, val_metrics = validate(model, val_loader, criterion, device, metrics)
            
            val_iou = val_metrics['mean_iou']
            
            # Log metrics
            writer.add_scalar('Loss/train', train_loss, epoch)
            writer.add_scalar('Loss/val', val_loss, epoch)
            writer.add_scalar('Metrics/mean_iou', val_iou, epoch)
            writer.add_scalar('Metrics/mean_dice', val_metrics['mean_dice'], epoch)
            writer.add_scalar('Metrics/pixel_accuracy', val_metrics['pixel_accuracy'], epoch)
            writer.add_scalar('Learning_Rate', optimizer.param_groups[0]['lr'], epoch)
            
            print(f"\nTrain Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Val IoU: {val_iou:.4f}")
            print(f"Val Dice: {val_metrics['mean_dice']:.4f}")
            print(f"Pixel Acc: {val_metrics['pixel_accuracy']:.4f}")
            
            # Save best model
            if val_iou > best_iou:
                best_iou = val_iou
                patience_counter = 0
                
                checkpoint_path = os.path.join(model_dir, f'best_model.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_iou': val_iou,
                    'val_metrics': val_metrics,
                }, checkpoint_path)
                
                print(f"✓ Saved best model (IoU: {best_iou:.4f})")
            else:
                patience_counter += 1
        
        # Step scheduler
        scheduler.step()
        
        # Early stopping
        if patience_counter >= train_cfg['early_stopping_patience']:
            print(f"\nEarly stopping triggered after {epoch} epochs")
            break
    
    # Save final model
    final_path = os.path.join(model_dir, 'final_model.pth')
    torch.save(model.state_dict(), final_path)
    
    writer.close()
    
    print(f"\n{'='*60}")
    print(f"Training complete for {model_name}")
    print(f"Best IoU: {best_iou:.4f}")
    print(f"Target IoU: {model_cfg['target_iou']:.2f}")
    print(f"Models saved to: {model_dir}")
    print(f"{'='*60}\n")
    
    return best_iou


def main():
    parser = argparse.ArgumentParser(description='Train floor plan segmentation models')
    parser.add_argument('--config', type=str, default='config/model_config.yaml',
                        help='Path to config file')
    parser.add_argument('--output', type=str, default='models/checkpoints',
                        help='Output directory for checkpoints')
    parser.add_argument('--model', type=str, choices=['resnet50', 'mobilenet_v2', 'both'],
                        default='both', help='Which model to train')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Check device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    
    print(f"Using device: {args.device}")
    
    # Train models
    results = {}
    
    if args.model in ['resnet50', 'both']:
        results['resnet50'] = train_model('resnet50', config, args.output, args.device)
    
    if args.model in ['mobilenet_v2', 'both']:
        results['mobilenet_v2'] = train_model('mobilenet_v2', config, args.output, args.device)
    
    # Summary
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    for model_name, best_iou in results.items():
        target = config['model']['variants']['primary' if model_name == 'resnet50' else 'secondary']['target_iou']
        status = "✓ PASSED" if best_iou >= target else "✗ BELOW TARGET"
        print(f"{model_name}: {best_iou:.4f} (target: {target:.2f}) {status}")
    print("="*60)


if __name__ == "__main__":
    main()
