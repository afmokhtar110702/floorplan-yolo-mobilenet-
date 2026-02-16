"""
Data Transformations and Augmentations

Albumentations pipelines for training and validation.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_training_augmentation(image_size=(512, 512)):
    """
    Training augmentation pipeline.
    
    Args:
        image_size: Target image size (H, W)
    
    Returns:
        Albumentations Compose object
    """
    train_transform = A.Compose([
        # Geometric transformations
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=90, p=0.5, border_mode=0),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.1,
            rotate_limit=45,
            border_mode=0,
            p=0.5
        ),
        
        # Color transformations
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),
        A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=20,
            val_shift_limit=20,
            p=0.3
        ),
        
        # Noise and blur
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
        A.GaussianBlur(blur_limit=(3, 5), p=0.3),
        
        # Resize if needed
        A.Resize(height=image_size[0], width=image_size[1], always_apply=True),
        
        # Normalize to ImageNet stats
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
        ),
    ])
    
    return train_transform


def get_validation_augmentation(image_size=(512, 512)):
    """
    Validation augmentation pipeline (minimal - just resize and normalize).
    
    Args:
        image_size: Target image size (H, W)
    
    Returns:
        Albumentations Compose object
    """
    val_transform = A.Compose([
        A.Resize(height=image_size[0], width=image_size[1], always_apply=True),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
        ),
    ])
    
    return val_transform


def get_test_augmentation(image_size=(512, 512)):
    """
    Test-time augmentation (TTA) pipeline.
    
    Can apply multiple transformations and average predictions.
    
    Args:
        image_size: Target image size (H, W)
    
    Returns:
        List of Albumentations Compose objects
    """
    # Base transform
    base = A.Compose([
        A.Resize(height=image_size[0], width=image_size[1], always_apply=True),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
        ),
    ])
    
    # Horizontal flip
    h_flip = A.Compose([
        A.HorizontalFlip(p=1.0),
        A.Resize(height=image_size[0], width=image_size[1], always_apply=True),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
        ),
    ])
    
    # Vertical flip
    v_flip = A.Compose([
        A.VerticalFlip(p=1.0),
        A.Resize(height=image_size[0], width=image_size[1], always_apply=True),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0,
        ),
    ])
    
    return [base, h_flip, v_flip]


def denormalize_image(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """
    Denormalize image for visualization.
    
    Args:
        image: Normalized image tensor (C, H, W) or numpy array
        mean: Normalization mean
        std: Normalization std
    
    Returns:
        Denormalized image (0-255 range, uint8)
    """
    import numpy as np
    import torch
    
    if isinstance(image, torch.Tensor):
        image = image.cpu().numpy()
    
    # Denormalize
    mean = np.array(mean).reshape(3, 1, 1)
    std = np.array(std).reshape(3, 1, 1)
    
    image = (image * std + mean) * 255.0
    image = np.clip(image, 0, 255).astype(np.uint8)
    
    # Convert CHW to HWC
    if image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))
    
    return image


if __name__ == "__main__":
    # Test transformations
    import numpy as np
    
    print("Testing augmentation pipelines...")
    
    # Create dummy image and mask
    image = np.random.randint(0, 255, (1000, 1000, 3), dtype=np.uint8)
    mask = np.random.randint(0, 5, (1000, 1000), dtype=np.uint8)
    
    # Test training augmentation
    train_aug = get_training_augmentation(image_size=(512, 512))
    transformed = train_aug(image=image, mask=mask)
    
    print(f"Original image shape: {image.shape}")
    print(f"Transformed image shape: {transformed['image'].shape}")
    print(f"Transformed mask shape: {transformed['mask'].shape}")
    
    # Test validation augmentation
    val_aug = get_validation_augmentation(image_size=(512, 512))
    transformed = val_aug(image=image, mask=mask)
    
    print(f"Validation image shape: {transformed['image'].shape}")
    
    # Test TTA
    tta_augs = get_test_augmentation(image_size=(512, 512))
    print(f"Number of TTA augmentations: {len(tta_augs)}")
    
    print("All tests passed!")
