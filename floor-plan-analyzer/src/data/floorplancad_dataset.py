"""
FloorPlanCAD Dataset Loader

PyTorch Dataset class for loading FloorPlanCAD via FiftyOne and extracting void masks.
"""

import os
from typing import Dict, List, Optional, Tuple

import cv2
import fiftyone as fo
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class FloorPlanCADDataset(Dataset):
    """
    PyTorch Dataset for FloorPlanCAD with void detection focus.
    
    Extracts void-related classes (elevator, escalator, stair, parking) from
    FloorPlanCAD's instance segmentation annotations.
    """
    
    # Class mapping: FloorPlanCAD class → Void category ID
    VOID_CLASS_MAPPING = {
        'elevator': 2,
        'escalator': 3,
        'stair': 4,
        'parking': 5,  # Configurable
    }
    
    # Custom void classes (to be added via fine-tuning)
    CUSTOM_VOID_MAPPING = {
        'atrium': 6,
        'mechanical_shaft': 7,
        'open_to_below': 8,
        'light_well': 9,
    }
    
    def __init__(
        self,
        fiftyone_dataset: Optional[fo.Dataset] = None,
        split: str = 'train',
        transform=None,
        target_size: Tuple[int, int] = (512, 512),
        include_parking: bool = True,
        custom_annotations_path: Optional[str] = None,
    ):
        """
        Args:
            fiftyone_dataset: FiftyOne dataset object. If None, will load from hub.
            split: Dataset split ('train', 'val', 'test')
            transform: Albumentations transform pipeline
            target_size: Target image size (H, W)
            include_parking: Whether to include parking as void class
            custom_annotations_path: Path to custom void annotations (JSON)
        """
        self.split = split
        self.transform = transform
        self.target_size = target_size
        self.include_parking = include_parking
        
        # Load FloorPlanCAD dataset
        if fiftyone_dataset is None:
            print("Loading FloorPlanCAD from HuggingFace...")
            from fiftyone.utils.huggingface import load_from_hub
            dataset_name = "Voxel51_FloorPlanCAD"
            if dataset_name in fo.list_datasets():
                fiftyone_dataset = fo.load_dataset(dataset_name)
            else:
                fiftyone_dataset = load_from_hub("Voxel51/FloorPlanCAD", name=dataset_name)
        
        self.dataset = fiftyone_dataset
        
        # Get samples for this split
        self.samples = self._split_dataset()
        
        # Load custom annotations if provided
        self.custom_annotations = None
        if custom_annotations_path and os.path.exists(custom_annotations_path):
            self.custom_annotations = self._load_custom_annotations(custom_annotations_path)
        
        print(f"Loaded {len(self.samples)} samples for split '{split}'")
    
    def _split_dataset(self) -> List:
        """Split dataset into train/val/test."""
        all_samples = list(self.dataset)
        n_samples = len(all_samples)
        
        # Split ratios: 80% train, 15% val, 5% test
        train_end = int(0.80 * n_samples)
        val_end = int(0.95 * n_samples)
        
        if self.split == 'train':
            return all_samples[:train_end]
        elif self.split == 'val':
            return all_samples[train_end:val_end]
        elif self.split == 'test':
            return all_samples[val_end:]
        else:
            raise ValueError(f"Unknown split: {self.split}")
    
    def _load_custom_annotations(self, path: str) -> Dict:
        """Load custom void annotations (COCO or custom format)."""
        import json
        with open(path, 'r') as f:
            return json.load(f)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns:
            dict with keys:
                - 'image': Tensor of shape (3, H, W)
                - 'mask': Tensor of shape (H, W) with class IDs
                - 'sample_id': str
        """
        sample = self.samples[idx]
        
        # Load image
        image_path = sample.filepath
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Create void mask from detections
        mask = self._create_void_mask(sample, image.shape[:2])
        
        # Resize
        if image.shape[:2] != self.target_size:
            image = cv2.resize(image, self.target_size[::-1], interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, self.target_size[::-1], interpolation=cv2.INTER_NEAREST)
        
        # Apply augmentations
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        
        # Convert to tensors
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask).long()
        
        return {
            'image': image,
            'mask': mask,
            'sample_id': sample.id,
        }
    
    def _create_void_mask(self, sample, image_shape: Tuple[int, int]) -> np.ndarray:
        """
        Create multi-class segmentation mask from FloorPlanCAD detections.
        
        Args:
            sample: FiftyOne sample with detections
            image_shape: (H, W) of original image
        
        Returns:
            mask: np.ndarray of shape (H, W) with class IDs:
                0 = background
                1 = floor (non-void)
                2 = elevator
                3 = escalator
                4 = stair
                5 = parking (optional)
                6-9 = custom void types (if available)
        """
        h, w = image_shape
        mask = np.zeros((h, w), dtype=np.uint8)
        
        # Assume floor by default (class 1)
        mask[:] = 1
        
        # Extract void regions from detections
        if hasattr(sample, 'detections') and sample.detections:
            detections = sample.detections.detections
            
            for detection in detections:
                label = detection.label
                
                # Check if this is a void class
                if label in self.VOID_CLASS_MAPPING:
                    # Skip parking if not included
                    if label == 'parking' and not self.include_parking:
                        continue
                    
                    class_id = self.VOID_CLASS_MAPPING[label]
                    
                    # Get polygon or bounding box
                    if hasattr(detection, 'mask'):
                        # Instance segmentation mask
                        instance_mask = detection.mask
                        mask[instance_mask > 0] = class_id
                    elif hasattr(detection, 'bounding_box'):
                        # Fallback to bounding box if mask not available
                        bbox = detection.bounding_box
                        x, y, bw, bh = bbox
                        x1 = int(x * w)
                        y1 = int(y * h)
                        x2 = int((x + bw) * w)
                        y2 = int((y + bh) * h)
                        mask[y1:y2, x1:x2] = class_id
        
        return mask
    
    @staticmethod
    def get_class_names() -> List[str]:
        """Get list of class names."""
        return [
            'background',
            'floor',
            'elevator',
            'escalator',
            'stair',
            'parking',
            'atrium',
            'mechanical_shaft',
            'open_to_below',
            'light_well',
        ]
    
    @staticmethod
    def get_class_colors() -> List[Tuple[int, int, int]]:
        """Get color map for visualization (RGB)."""
        return [
            (0, 0, 0),        # background - black
            (255, 255, 255),  # floor - white
            (255, 0, 0),      # elevator - red
            (0, 255, 0),      # escalator - green
            (0, 0, 255),      # stair - blue
            (255, 255, 0),    # parking - yellow
            (255, 0, 255),    # atrium - magenta
            (0, 255, 255),    # mechanical_shaft - cyan
            (128, 0, 128),    # open_to_below - purple
            (255, 165, 0),    # light_well - orange
        ]


def load_floorplancad(
    split: str = 'train',
    transform=None,
    batch_size: int = 8,
    num_workers: int = 4,
    **kwargs
) -> torch.utils.data.DataLoader:
    """
    Convenience function to load FloorPlanCAD dataset.
    
    Args:
        split: 'train', 'val', or 'test'
        transform: Albumentations transform
        batch_size: Batch size
        num_workers: Number of data loading workers
        **kwargs: Additional arguments for FloorPlanCADDataset
    
    Returns:
        DataLoader
    """
    dataset = FloorPlanCADDataset(split=split, transform=transform, **kwargs)
    
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
    )
    
    return loader


if __name__ == "__main__":
    # Test dataset loading
    print("Testing FloorPlanCAD dataset loader...")
    
    dataset = FloorPlanCADDataset(split='train', target_size=(512, 512))
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Classes: {dataset.get_class_names()}")
    
    # Load one sample
    sample = dataset[0]
    print(f"Image shape: {sample['image'].shape}")
    print(f"Mask shape: {sample['mask'].shape}")
    print(f"Unique classes in mask: {torch.unique(sample['mask'])}")
