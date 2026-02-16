"""
Scale Detection Module

Phase 1: Manual scale input via CLI/GUI prompt
Phase 2: Automated OCR-based scale detection (to be implemented)
"""

import json
import os
from typing import Dict, Optional, Tuple

import cv2
import numpy as np


class ScaleDetector:
    """
    Detects scale information from floor plans.
    
    Two-phase approach:
    - Phase 1 (Month 1-2): Manual input via CLI/GUI
    - Phase 2 (Month 2+): Automated OCR detection
    """
    
    def __init__(self, mode: str = 'manual', scales_json_path: str = 'data/annotations/scales.json'):
        """
        Args:
            mode: 'manual' or 'auto'
            scales_json_path: Path to JSON file storing scale metadata
        """
        if mode not in ['manual', 'auto']:
            raise ValueError(f"Invalid mode: {mode}. Must be 'manual' or 'auto'")
        
        self.mode = mode
        self.scales_json_path = scales_json_path
        
        # Load existing scales if available
        self.scales_db = self._load_scales_db()
        
        # Initialize OCR reader for Phase 2
        if mode == 'auto':
            try:
                import easyocr
                self.ocr_reader = easyocr.Reader(['en'])
                print("EasyOCR initialized for automated scale detection")
            except ImportError:
                print("Warning: EasyOCR not installed. Install with: pip install easyocr")
                self.ocr_reader = None
    
    def _load_scales_db(self) -> Dict:
        """Load existing scale metadata from JSON."""
        if os.path.exists(self.scales_json_path):
            with open(self.scales_json_path, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_scales_db(self):
        """Save scale metadata to JSON."""
        os.makedirs(os.path.dirname(self.scales_json_path), exist_ok=True)
        with open(self.scales_json_path, 'w') as f:
            json.dump(self.scales_db, f, indent=2)
    
    def detect_scale(
        self,
        image: np.ndarray,
        floor_plan_id: str,
        force_manual: bool = False
    ) -> Dict:
        """
        Detect scale from floor plan image.
        
        Args:
            image: Floor plan image (H, W, 3)
            floor_plan_id: Unique identifier for this floor plan
            force_manual: Force manual input even in auto mode
        
        Returns:
            dict with:
                - 'ratio': str (e.g., '1:400')
                - 'pixels_per_meter': float
                - 'confidence': float (0-1)
                - 'method': str ('manual', 'text', 'scale_bar', 'grid')
        """
        # Check if scale already stored
        if floor_plan_id in self.scales_db:
            print(f"Using cached scale for {floor_plan_id}")
            return self.scales_db[floor_plan_id]
        
        # Determine detection method
        if self.mode == 'manual' or force_manual:
            result = self.manual_scale_input(floor_plan_id, image)
        else:
            result = self.auto_detect_scale(image, floor_plan_id)
        
        # Store in database
        self.scales_db[floor_plan_id] = result
        self._save_scales_db()
        
        return result
    
    def manual_scale_input(
        self,
        floor_plan_id: str,
        image: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Phase 1: Prompt user for manual scale input.
        
        Args:
            floor_plan_id: Floor plan identifier
            image: Optional image to display for reference
        
        Returns:
            Scale metadata dictionary
        """
        print(f"\n{'='*60}")
        print(f"MANUAL SCALE INPUT - Floor Plan: {floor_plan_id}")
        print(f"{'='*60}")
        
        # Show image if provided (optional, requires GUI)
        if image is not None:
            try:
                # Resize for display
                h, w = image.shape[:2]
                display_h = 600
                display_w = int(w * display_h / h)
                display_img = cv2.resize(image, (display_w, display_h))
                
                cv2.imshow(f"Floor Plan: {floor_plan_id}", display_img)
                cv2.waitKey(1)
            except Exception as e:
                print(f"Could not display image: {e}")
        
        # Prompt for scale ratio
        print("\nCommon scales:")
        print("  - 1:50  (very detailed)")
        print("  - 1:100 (detailed)")
        print("  - 1:200 (standard)")
        print("  - 1:400 (mall/large building)")
        print("  - 1:500 (overview)")
        
        while True:
            scale_str = input("\nEnter scale ratio (e.g., 1:400) or 'skip' to skip: ").strip()
            
            if scale_str.lower() == 'skip':
                return {
                    'ratio': 'unknown',
                    'pixels_per_meter': None,
                    'confidence': 0.0,
                    'method': 'manual_skipped'
                }
            
            # Parse scale ratio
            try:
                if ':' in scale_str:
                    parts = scale_str.split(':')
                    numerator = float(parts[0])
                    denominator = float(parts[1])
                    scale_ratio = denominator / numerator
                else:
                    scale_ratio = float(scale_str)
                
                # Validate
                if scale_ratio <= 0:
                    print("Error: Scale ratio must be positive")
                    continue
                
                break
            except (ValueError, IndexError):
                print("Error: Invalid format. Use format like '1:400' or just '400'")
                continue
        
        # Optional: Ask for pixels per meter if image provided
        pixels_per_meter = None
        if image is not None:
            measure = input("\nMeasure a known distance? (y/n): ").strip().lower()
            if measure == 'y':
                print("Click two points on the image to measure distance...")
                # TODO: Implement interactive measurement
                # For now, just ask for input
                try:
                    known_distance = float(input("Enter known distance in meters: "))
                    # User would click two points, but for CLI just estimate
                    # Typically: pixels_per_meter = pixels_measured / known_distance
                    # Placeholder calculation
                    pixels_per_meter = 100.0 / known_distance  # Placeholder
                except ValueError:
                    print("Skipping measurement")
        
        # Close window if opened
        try:
            cv2.destroyAllWindows()
        except:
            pass
        
        result = {
            'ratio': f"1:{int(scale_ratio)}",
            'scale_number': scale_ratio,
            'pixels_per_meter': pixels_per_meter,
            'confidence': 1.0,
            'method': 'manual',
            'floor_plan_id': floor_plan_id
        }
        
        print(f"\n✓ Scale recorded: {result['ratio']}")
        
        return result
    
    def auto_detect_scale(
        self,
        image: np.ndarray,
        floor_plan_id: str
    ) -> Dict:
        """
        Phase 2: Automated scale detection using OCR.
        
        Args:
            image: Floor plan image
            floor_plan_id: Floor plan identifier
        
        Returns:
            Scale metadata dictionary
        """
        print(f"Attempting automatic scale detection for {floor_plan_id}...")
        
        # Try multiple methods
        methods = [
            self._detect_scale_text,
            self._detect_scale_bar,
        ]
        
        for method in methods:
            try:
                result = method(image)
                if result and result['confidence'] > 0.5:
                    result['floor_plan_id'] = floor_plan_id
                    print(f"✓ Detected scale: {result['ratio']} (method: {result['method']})")
                    return result
            except Exception as e:
                print(f"Method {method.__name__} failed: {e}")
                continue
        
        # Fallback to manual input
        print("Automatic detection failed. Falling back to manual input.")
        return self.manual_scale_input(floor_plan_id, image)
    
    def _detect_scale_text(self, image: np.ndarray) -> Optional[Dict]:
        """Detect scale from text labels using OCR."""
        if self.ocr_reader is None:
            return None
        
        # Run OCR
        results = self.ocr_reader.readtext(image)
        
        # Look for scale patterns
        import re
        scale_pattern = r'(?:scale|SCALE)\s*[:=]?\s*1\s*[:]\s*(\d+)'
        
        for (bbox, text, confidence) in results:
            match = re.search(scale_pattern, text, re.IGNORECASE)
            if match:
                scale_num = int(match.group(1))
                return {
                    'ratio': f'1:{scale_num}',
                    'scale_number': scale_num,
                    'pixels_per_meter': None,  # Would need to measure
                    'confidence': confidence,
                    'method': 'text_ocr',
                    'text': text
                }
        
        return None
    
    def _detect_scale_bar(self, image: np.ndarray) -> Optional[Dict]:
        """Detect scale bar using Hough line transform."""
        # TODO: Implement scale bar detection
        # This is more complex and would involve:
        # 1. Detecting horizontal lines at bottom of image
        # 2. Finding text near the lines indicating distance
        # 3. Calculating pixels per meter
        
        return None


if __name__ == "__main__":
    # Test scale detector
    detector = ScaleDetector(mode='manual')
    
    # Test with dummy image
    dummy_image = np.zeros((1000, 1000, 3), dtype=np.uint8)
    
    result = detector.detect_scale(
        dummy_image,
        floor_plan_id='test_plan_001'
    )
    
    print(f"\nResult: {result}")
    
    # Test loading cached scale
    result2 = detector.detect_scale(
        dummy_image,
        floor_plan_id='test_plan_001'
    )
    
    print(f"\nCached result: {result2}")
