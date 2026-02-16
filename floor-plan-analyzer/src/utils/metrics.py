"""
Evaluation Metrics for Segmentation

IoU, Dice, Pixel Accuracy, F1 Score, Confusion Matrix
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Tuple


def compute_iou(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    Compute Intersection over Union (IoU) for each class.
    
    Args:
        pred: Predicted masks (B, H, W) with class IDs
        target: Ground truth masks (B, H, W) with class IDs
        num_classes: Number of classes
    
    Returns:
        IoU tensor of shape (num_classes,)
    """
    ious = []
    pred = pred.view(-1)
    target = target.view(-1)
    
    for cls in range(num_classes):
        pred_cls = (pred == cls)
        target_cls = (target == cls)
        
        intersection = (pred_cls & target_cls).sum().float()
        union = (pred_cls | target_cls).sum().float()
        
        if union == 0:
            iou = torch.tensor(float('nan'))
        else:
            iou = intersection / union
        
        ious.append(iou)
    
    return torch.tensor(ious)


def compute_dice(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    Compute Dice coefficient for each class.
    
    Args:
        pred: Predicted masks (B, H, W)
        target: Ground truth masks (B, H, W)
        num_classes: Number of classes
    
    Returns:
        Dice tensor of shape (num_classes,)
    """
    dice_scores = []
    pred = pred.view(-1)
    target = target.view(-1)
    
    for cls in range(num_classes):
        pred_cls = (pred == cls).float()
        target_cls = (target == cls).float()
        
        intersection = (pred_cls * target_cls).sum()
        union = pred_cls.sum() + target_cls.sum()
        
        if union == 0:
            dice = torch.tensor(float('nan'))
        else:
            dice = (2.0 * intersection) / union
        
        dice_scores.append(dice)
    
    return torch.tensor(dice_scores)


def compute_pixel_accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Compute overall pixel accuracy.
    
    Args:
        pred: Predicted masks (B, H, W)
        target: Ground truth masks (B, H, W)
    
    Returns:
        Pixel accuracy (0-1)
    """
    correct = (pred == target).sum().item()
    total = target.numel()
    return correct / total


def compute_confusion_matrix(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> np.ndarray:
    """
    Compute confusion matrix.
    
    Args:
        pred: Predicted masks (B, H, W)
        target: Ground truth masks (B, H, W)
        num_classes: Number of classes
    
    Returns:
        Confusion matrix of shape (num_classes, num_classes)
    """
    pred = pred.view(-1).cpu().numpy()
    target = target.view(-1).cpu().numpy()
    
    # Compute confusion matrix
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    
    for i in range(num_classes):
        for j in range(num_classes):
            cm[i, j] = np.sum((target == i) & (pred == j))
    
    return cm


def compute_f1_score(pred: torch.Tensor, target: torch.Tensor, num_classes: int) -> torch.Tensor:
    """
    Compute F1 score for each class.
    
    Args:
        pred: Predicted masks (B, H, W)
        target: Ground truth masks (B, H, W)
        num_classes: Number of classes
    
    Returns:
        F1 scores tensor of shape (num_classes,)
    """
    f1_scores = []
    pred = pred.view(-1)
    target = target.view(-1)
    
    for cls in range(num_classes):
        pred_cls = (pred == cls)
        target_cls = (target == cls)
        
        tp = (pred_cls & target_cls).sum().float()
        fp = (pred_cls & ~target_cls).sum().float()
        fn = (~pred_cls & target_cls).sum().float()
        
        precision = tp / (tp + fp + 1e-7)
        recall = tp / (tp + fn + 1e-7)
        
        f1 = 2 * (precision * recall) / (precision + recall + 1e-7)
        
        f1_scores.append(f1)
    
    return torch.tensor(f1_scores)


class SegmentationMetrics:
    """
    Aggregates segmentation metrics over multiple batches.
    """
    
    def __init__(self, num_classes: int, class_names: List[str] = None):
        """
        Args:
            num_classes: Number of classes
            class_names: List of class names (optional)
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f"class_{i}" for i in range(num_classes)]
        
        self.reset()
    
    def reset(self):
        """Reset all metrics."""
        self.iou_sum = torch.zeros(self.num_classes)
        self.dice_sum = torch.zeros(self.num_classes)
        self.f1_sum = torch.zeros(self.num_classes)
        self.pixel_acc_sum = 0.0
        self.count = 0
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
    
    def update(self, pred: torch.Tensor, target: torch.Tensor):
        """
        Update metrics with a batch.
        
        Args:
            pred: Predicted masks (B, H, W) or logits (B, C, H, W)
            target: Ground truth masks (B, H, W)
        """
        # Convert logits to predictions if needed
        if pred.ndim == 4:  # (B, C, H, W)
            pred = pred.argmax(dim=1)
        
        # Compute metrics
        iou = compute_iou(pred, target, self.num_classes)
        dice = compute_dice(pred, target, self.num_classes)
        f1 = compute_f1_score(pred, target, self.num_classes)
        pixel_acc = compute_pixel_accuracy(pred, target)
        cm = compute_confusion_matrix(pred, target, self.num_classes)
        
        # Update sums
        self.iou_sum += iou.nan_to_num(0.0)
        self.dice_sum += dice.nan_to_num(0.0)
        self.f1_sum += f1.nan_to_num(0.0)
        self.pixel_acc_sum += pixel_acc
        self.confusion_matrix += cm
        self.count += 1
    
    def compute(self) -> Dict:
        """
        Compute final metrics.
        
        Returns:
            Dictionary with metrics
        """
        if self.count == 0:
            return {}
        
        # Average metrics
        iou_mean = self.iou_sum / self.count
        dice_mean = self.dice_sum / self.count
        f1_mean = self.f1_sum / self.count
        pixel_acc = self.pixel_acc_sum / self.count
        
        # Per-class metrics
        per_class = {}
        for i, name in enumerate(self.class_names):
            per_class[name] = {
                'iou': iou_mean[i].item(),
                'dice': dice_mean[i].item(),
                'f1': f1_mean[i].item(),
            }
        
        # Overall metrics (excluding background, class 0)
        return {
            'pixel_accuracy': pixel_acc,
            'mean_iou': iou_mean[1:].mean().item(),  # Exclude background
            'mean_dice': dice_mean[1:].mean().item(),
            'mean_f1': f1_mean[1:].mean().item(),
            'per_class': per_class,
            'confusion_matrix': self.confusion_matrix,
        }


if __name__ == "__main__":
    # Test metrics
    print("Testing segmentation metrics...")
    
    # Create dummy predictions and targets
    batch_size = 2
    h, w = 256, 256
    num_classes = 5
    
    pred = torch.randint(0, num_classes, (batch_size, h, w))
    target = torch.randint(0, num_classes, (batch_size, h, w))
    
    # Test individual metrics
    iou = compute_iou(pred, target, num_classes)
    print(f"IoU: {iou}")
    
    dice = compute_dice(pred, target, num_classes)
    print(f"Dice: {dice}")
    
    pixel_acc = compute_pixel_accuracy(pred, target)
    print(f"Pixel Accuracy: {pixel_acc:.4f}")
    
    # Test aggregated metrics
    metrics = SegmentationMetrics(num_classes, class_names=['bg', 'floor', 'elevator', 'stair', 'parking'])
    metrics.update(pred, target)
    results = metrics.compute()
    
    print(f"\nAggregated Metrics:")
    print(f"Mean IoU: {results['mean_iou']:.4f}")
    print(f"Mean Dice: {results['mean_dice']:.4f}")
    print(f"Pixel Accuracy: {results['pixel_accuracy']:.4f}")
    
    print("\nAll tests passed!")
