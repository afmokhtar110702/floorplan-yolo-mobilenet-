#!/usr/bin/env python3
"""
YOLO Dataset Splitter
Splits a flat YOLO dataset into train/val directories with stratification by class distribution.
"""

import os
import shutil
import yaml
from pathlib import Path
from collections import defaultdict
import random
from datetime import datetime

class YOLODatasetSplitter:
    def __init__(self, dataset_path, train_ratio=0.8, seed=42):
        """
        Initialize the YOLO dataset splitter.
        
        Args:
            dataset_path: Path to the dataset root directory
            train_ratio: Ratio of training data (default 0.8 for 80/20 split)
            seed: Random seed for reproducibility
        """
        self.dataset_path = Path(dataset_path)
        self.images_dir = self.dataset_path / 'images'
        self.labels_dir = self.dataset_path / 'labels'
        self.train_ratio = train_ratio
        self.seed = seed
        random.seed(seed)
        
        self.images_train = self.images_dir / 'train'
        self.images_val = self.images_dir / 'val'
        self.labels_train = self.labels_dir / 'train'
        self.labels_val = self.labels_dir / 'val'
        
    def validate_dataset(self):
        """Validate that the dataset structure is correct."""
        print("=" * 70)
        print("VALIDATING DATASET STRUCTURE")
        print("=" * 70)
        
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        if not self.labels_dir.exists():
            raise FileNotFoundError(f"Labels directory not found: {self.labels_dir}")
        
        image_files = sorted([f for f in self.images_dir.iterdir() if f.is_file()])
        label_files = sorted([f for f in self.labels_dir.iterdir() if f.is_file()])
        
        print(f"✓ Found {len(image_files)} image files")
        print(f"✓ Found {len(label_files)} label files")
        
        if not image_files:
            raise ValueError("No image files found in images directory")
        if not label_files:
            raise ValueError("No label files found in labels directory")
        
        return len(image_files), len(label_files)
    
    def backup_directories(self):
        """Create backups of original directories before making changes."""
        print("\n" + "=" * 70)
        print("CREATING BACKUPS")
        print("=" * 70)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Backup images directory
        images_backup = self.images_dir.parent / f"images_backup_{timestamp}"
        if self.images_dir.exists() and not (self.images_train.exists() or self.images_val.exists()):
            shutil.copytree(self.images_dir, images_backup, dirs_exist_ok=True)
            print(f"✓ Backed up images to: {images_backup}")
        
        # Backup labels directory
        labels_backup = self.labels_dir.parent / f"labels_backup_{timestamp}"
        if self.labels_dir.exists() and not (self.labels_train.exists() or self.labels_val.exists()):
            shutil.copytree(self.labels_dir, labels_backup, dirs_exist_ok=True)
            print(f"✓ Backed up labels to: {labels_backup}")
        
        return images_backup, labels_backup
    
    def extract_classes_from_labels(self, label_file):
        """Extract class IDs from a YOLO label file."""
        classes = set()
        try:
            with open(label_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        class_id = int(line.split()[0])
                        classes.add(class_id)
        except Exception as e:
            print(f"Warning: Could not read {label_file}: {e}")
        return classes
    
    def get_stratification_key(self, label_file):
        """
        Get stratification key based on class distribution.
        Groups samples by their primary class.
        """
        classes = self.extract_classes_from_labels(label_file)
        if not classes:
            return "no_class"  # Group empty label files together
        return min(classes)  # Use smallest class ID as key
    
    def prepare_directories(self):
        """Create train/val subdirectories."""
        print("\n" + "=" * 70)
        print("PREPARING DIRECTORIES")
        print("=" * 70)
        
        for dir_path in [self.images_train, self.images_val, self.labels_train, self.labels_val]:
            dir_path.mkdir(parents=True, exist_ok=True)
            print(f"✓ Created directory: {dir_path}")
    
    def split_dataset(self):
        """Split dataset into train/val sets with stratification."""
        print("\n" + "=" * 70)
        print("SPLITTING DATASET")
        print("=" * 70)
        
        # Get all image files
        image_files = sorted([f for f in self.images_dir.iterdir() if f.is_file()])
        
        # Group files by stratification key
        stratified_groups = defaultdict(list)
        
        for img_file in image_files:
            label_file = self.labels_dir / (img_file.stem + '.txt')
            strat_key = self.get_stratification_key(label_file)
            stratified_groups[strat_key].append(img_file)
        
        print(f"✓ Grouped samples into {len(stratified_groups)} stratification groups")
        
        # Split each group
        train_files = []
        val_files = []
        
        for strat_key, files in stratified_groups.items():
            random.shuffle(files)
            split_point = int(len(files) * self.train_ratio)
            train_files.extend(files[:split_point])
            val_files.extend(files[split_point:])
        
        print(f"✓ Train set: {len(train_files)} samples ({len(train_files)/len(image_files)*100:.1f}%)")
        print(f"✓ Val set: {len(val_files)} samples ({len(val_files)/len(image_files)*100:.1f}%)")
        
        return train_files, val_files
    
    def copy_files(self, train_files, val_files):
        """Copy files to train/val directories."""
        print("\n" + "=" * 70)
        print("COPYING FILES")
        print("=" * 70)
        
        total_files = len(train_files) + len(val_files)
        current_file = 0
        
        # Copy training files
        for img_file in train_files:
            current_file += 1
            label_file = self.labels_dir / (img_file.stem + '.txt')
            
            # Copy image
            shutil.copy2(img_file, self.images_train / img_file.name)
            
            # Copy label if it exists
            if label_file.exists():
                shutil.copy2(label_file, self.labels_train / label_file.name)
            
            if current_file % max(1, total_files // 10) == 0:
                print(f"  Progress: {current_file}/{total_files} files copied...")
        
        # Copy validation files
        for img_file in val_files:
            current_file += 1
            label_file = self.labels_dir / (img_file.stem + '.txt')
            
            # Copy image
            shutil.copy2(img_file, self.images_val / img_file.name)
            
            # Copy label if it exists
            if label_file.exists():
                shutil.copy2(label_file, self.labels_val / label_file.name)
            
            if current_file % max(1, total_files // 10) == 0:
                print(f"  Progress: {current_file}/{total_files} files copied...")
        
        print(f"✓ Finished copying all files")
    
    def update_data_yaml(self):
        """Update data.yaml with new paths."""
        print("\n" + "=" * 70)
        print("UPDATING data.yaml")
        print("=" * 70)
        
        data_yaml_path = self.dataset_path / 'data.yaml'
        
        # Load existing data.yaml if it exists
        data_yaml_content = {}
        if data_yaml_path.exists():
            with open(data_yaml_path, 'r') as f:
                data_yaml_content = yaml.safe_load(f) or {}
        
        # Update paths
        data_yaml_content['path'] = str(self.dataset_path)
        data_yaml_content['train'] = 'images/train'
        data_yaml_content['val'] = 'images/val'
        
        # Write updated data.yaml
        with open(data_yaml_path, 'w') as f:
            yaml.dump(data_yaml_content, f, default_flow_style=False, sort_keys=False)
        
        print(f"✓ Updated data.yaml")
        print(f"  path: {data_yaml_content['path']}")
        print(f"  train: {data_yaml_content['train']}")
        print(f"  val: {data_yaml_content['val']}")
    
    def verify_split(self, train_files, val_files):
        """Verify the split and display statistics."""
        print("\n" + "=" * 70)
        print("VERIFICATION REPORT")
        print("=" * 70)
        
        # Count files in directories
        train_images = len(list(self.images_train.iterdir()))
        val_images = len(list(self.images_val.iterdir()))
        train_labels = len(list(self.labels_train.iterdir()))
        val_labels = len(list(self.labels_val.iterdir()))
        
        total_images = train_images + val_images
        
        print(f"\n{'IMAGES':<20}")
        print(f"  Train: {train_images:>6} ({train_images/total_images*100:>5.1f}%)")
        print(f"  Val:   {val_images:>6} ({val_images/total_images*100:>5.1f}%)")
        print(f"  Total: {total_images:>6}")
        
        print(f"\n{'LABELS':<20}")
        print(f"  Train: {train_labels:>6}")
        print(f"  Val:   {val_labels:>6}")
        print(f"  Total: {train_labels + val_labels:>6}")
        
        # Check for missing labels
        missing_labels = 0
        for img_file in self.images_train.iterdir():
            label_file = self.labels_train / (img_file.stem + '.txt')
            if not label_file.exists():
                missing_labels += 1
        
        for img_file in self.images_val.iterdir():
            label_file = self.labels_val / (img_file.stem + '.txt')
            if not label_file.exists():
                missing_labels += 1
        
        if missing_labels > 0:
            print(f"\n⚠ Warning: {missing_labels} images have missing labels")
        else:
            print(f"\n✓ All images have corresponding labels")
        
        print("\n" + "=" * 70)
        print("SPLIT COMPLETED SUCCESSFULLY")
        print("=" * 70)
    
    def run(self):
        """Execute the complete splitting process."""
        try:
            print("\nYOLO Dataset Splitter")
            print(f"Dataset: {self.dataset_path}")
            print(f"Train/Val Ratio: {self.train_ratio:.0%}/{1-self.train_ratio:.0%}")
            
            # Step 1: Validate
            num_images, num_labels = self.validate_dataset()
            
            # Step 2: Backup
            self.backup_directories()
            
            # Step 3: Prepare directories
            self.prepare_directories()
            
            # Step 4: Split dataset
            train_files, val_files = self.split_dataset()
            
            # Step 5: Copy files
            self.copy_files(train_files, val_files)
            
            # Step 6: Update data.yaml
            self.update_data_yaml()
            
            # Step 7: Verify
            self.verify_split(train_files, val_files)
            
            print("\n✓ Dataset split completed successfully!")
            return True
            
        except Exception as e:
            print(f"\n✗ Error during dataset splitting: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Split a flat YOLO dataset into train/val directories'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default='/home/amir/Desktop/floorplan/YoLov8/FloorPlanCAD_YOLOv8_Full',
        help='Path to dataset root directory'
    )
    parser.add_argument(
        '--train-ratio',
        type=float,
        default=0.8,
        help='Training set ratio (default: 0.8 for 80/20 split)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    splitter = YOLODatasetSplitter(
        dataset_path=args.dataset,
        train_ratio=args.train_ratio,
        seed=args.seed
    )
    
    success = splitter.run()
    exit(0 if success else 1)


if __name__ == '__main__':
    main()
