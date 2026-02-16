"""
Visualization Utilities

Functions for plotting floor plans, masks, predictions, and metrics.
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from typing import List, Optional, Tuple


def visualize_sample(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    pred: Optional[np.ndarray] = None,
    class_colors: Optional[List[Tuple[int, int, int]]] = None,
    class_names: Optional[List[str]] = None,
    alpha: float = 0.5,
    figsize: Tuple[int, int] = (15, 5)
):
    """
    Visualize image, ground truth mask, and prediction.
    
    Args:
        image: RGB image (H, W, 3)
        mask: Ground truth mask (H, W) with class IDs
        pred: Predicted mask (H, W) with class IDs
        class_colors: List of (R, G, B) colors for each class
        class_names: List of class names
        alpha: Transparency for mask overlay
        figsize: Figure size
    """
    n_plots = 1 + (mask is not None) + (pred is not None)
    
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    if n_plots == 1:
        axes = [axes]
    
    # Plot image
    axes[0].imshow(image)
    axes[0].set_title('Floor Plan Image')
    axes[0].axis('off')
    
    plot_idx = 1
    
    # Plot ground truth mask
    if mask is not None:
        overlay = create_mask_overlay(image, mask, class_colors, alpha)
        axes[plot_idx].imshow(overlay)
        axes[plot_idx].set_title('Ground Truth')
        axes[plot_idx].axis('off')
        plot_idx += 1
    
    # Plot prediction
    if pred is not None:
        overlay = create_mask_overlay(image, pred, class_colors, alpha)
        axes[plot_idx].imshow(overlay)
        axes[plot_idx].set_title('Prediction')
        axes[plot_idx].axis('off')
    
    plt.tight_layout()
    return fig


def create_mask_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    class_colors: Optional[List[Tuple[int, int, int]]] = None,
    alpha: float = 0.5
) -> np.ndarray:
    """
    Create colored mask overlay on image.
    
    Args:
        image: RGB image (H, W, 3), values 0-255
        mask: Mask (H, W) with class IDs
        class_colors: List of (R, G, B) colors for each class
        alpha: Transparency (0-1)
    
    Returns:
        Overlayed image (H, W, 3)
    """
    # Default colors if not provided
    if class_colors is None:
        num_classes = int(mask.max()) + 1
        class_colors = generate_colors(num_classes)
    
    # Create colored mask
    h, w = mask.shape
    colored_mask = np.zeros((h, w, 3), dtype=np.uint8)
    
    for class_id, color in enumerate(class_colors):
        colored_mask[mask == class_id] = color
    
    # Blend with image
    if image.dtype == np.float32 or image.dtype == np.float64:
        image = (image * 255).astype(np.uint8)
    
    overlay = cv2.addWeighted(image, 1 - alpha, colored_mask, alpha, 0)
    
    return overlay


def generate_colors(num_classes: int) -> List[Tuple[int, int, int]]:
    """
    Generate distinct colors for visualization.
    
    Args:
        num_classes: Number of classes
    
    Returns:
        List of (R, G, B) tuples
    """
    colors = []
    for i in range(num_classes):
        hue = int(180 * i / num_classes)
        color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2RGB)[0][0]
        colors.append(tuple(map(int, color)))
    
    return colors


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    normalize: bool = True,
    figsize: Tuple[int, int] = (10, 8)
):
    """
    Plot confusion matrix as heatmap.
    
    Args:
        cm: Confusion matrix (num_classes, num_classes)
        class_names: List of class names
        normalize: Whether to normalize by row
        figsize: Figure size
    """
    if normalize:
        cm = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-7)
    
    plt.figure(figsize=figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt='.2f' if normalize else 'd',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Normalized Count' if normalize else 'Count'}
    )
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    
    return plt.gcf()


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    val_ious: List[float],
    figsize: Tuple[int, int] = (12, 4)
):
    """
    Plot training and validation curves.
    
    Args:
        train_losses: List of training losses per epoch
        val_losses: List of validation losses per epoch
        val_ious: List of validation IoU scores per epoch
        figsize: Figure size
    """
    epochs = range(1, len(train_losses) + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Loss curves
    axes[0].plot(epochs, train_losses, 'b-', label='Train Loss')
    axes[0].plot(epochs, val_losses, 'r-', label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # IoU curve
    axes[1].plot(epochs, val_ious, 'g-', label='Val IoU')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('IoU')
    axes[1].set_title('Validation IoU')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_class_metrics(
    per_class_metrics: dict,
    metric_name: str = 'iou',
    figsize: Tuple[int, int] = (10, 6)
):
    """
    Plot per-class metrics as bar chart.
    
    Args:
        per_class_metrics: Dict mapping class names to metric dicts
        metric_name: Metric to plot ('iou', 'dice', 'f1')
        figsize: Figure size
    """
    class_names = list(per_class_metrics.keys())
    values = [per_class_metrics[name][metric_name] for name in class_names]
    
    plt.figure(figsize=figsize)
    bars = plt.bar(range(len(class_names)), values)
    
    # Color bars
    for i, bar in enumerate(bars):
        if values[i] >= 0.9:
            bar.set_color('green')
        elif values[i] >= 0.7:
            bar.set_color('orange')
        else:
            bar.set_color('red')
    
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha='right')
    plt.ylabel(metric_name.upper())
    plt.title(f'Per-Class {metric_name.upper()} Scores')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    return plt.gcf()


def save_prediction_comparison(
    image: np.ndarray,
    mask: np.ndarray,
    pred: np.ndarray,
    save_path: str,
    class_colors: Optional[List[Tuple[int, int, int]]] = None
):
    """
    Save side-by-side comparison of image, ground truth, and prediction.
    
    Args:
        image: RGB image (H, W, 3)
        mask: Ground truth mask (H, W)
        pred: Predicted mask (H, W)
        save_path: Output file path
        class_colors: List of class colors
    """
    fig = visualize_sample(image, mask, pred, class_colors)
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


if __name__ == "__main__":
    # Test visualization
    print("Testing visualization functions...")
    
    # Create dummy data
    h, w = 512, 512
    image = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
    mask = np.random.randint(0, 5, (h, w), dtype=np.uint8)
    pred = np.random.randint(0, 5, (h, w), dtype=np.uint8)
    
    # Test visualization
    fig = visualize_sample(image, mask, pred)
    plt.show()
    
    # Test confusion matrix
    cm = np.random.randint(0, 100, (5, 5))
    class_names = ['bg', 'floor', 'elevator', 'stair', 'parking']
    fig = plot_confusion_matrix(cm, class_names)
    plt.show()
    
    print("All tests passed!")
