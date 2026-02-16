"""
PDF Processing Module

Extracts floor plan images from PDF files using PyMuPDF.
"""

import os
from typing import List, Optional, Tuple

import cv2
import fitz  # PyMuPDF
import numpy as np
from PIL import Image


class PDFProcessor:
    """
    Converts PDF floor plans to processable images.
    """
    
    def __init__(self, dpi: int = 300, output_format: str = 'PNG'):
        """
        Args:
            dpi: Resolution for image extraction (default 300)
            output_format: Output image format ('PNG', 'JPEG')
        """
        self.dpi = dpi
        self.output_format = output_format
        self.zoom = dpi / 72.0  # PDF standard is 72 DPI
    
    def extract_pages(
        self,
        pdf_path: str,
        output_dir: Optional[str] = None,
        page_range: Optional[Tuple[int, int]] = None
    ) -> List[np.ndarray]:
        """
        Extract all pages from PDF as images.
        
        Args:
            pdf_path: Path to PDF file
            output_dir: Optional directory to save images
            page_range: Optional tuple (start, end) for page range
        
        Returns:
            List of images as numpy arrays (H, W, 3) in RGB format
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        
        # Open PDF
        doc = fitz.open(pdf_path)
        images = []
        
        # Determine page range
        start_page = page_range[0] if page_range else 0
        end_page = page_range[1] if page_range else len(doc)
        
        print(f"Extracting pages {start_page} to {end_page} from {pdf_path}")
        
        for page_num in range(start_page, end_page):
            page = doc[page_num]
            
            # Render page to image
            mat = fitz.Matrix(self.zoom, self.zoom)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            
            # Convert to numpy array
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, pix.n
            )
            
            # Convert to RGB if needed
            if pix.n == 4:  # RGBA
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
            elif pix.n == 1:  # Grayscale
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            
            images.append(img)
            
            # Save if output directory provided
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
                output_path = os.path.join(
                    output_dir,
                    f"{os.path.basename(pdf_path).replace('.pdf', '')}_page_{page_num:03d}.{self.output_format.lower()}"
                )
                cv2.imwrite(output_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        
        doc.close()
        print(f"Extracted {len(images)} pages")
        
        return images
    
    def detect_floor_plans(
        self,
        images: List[np.ndarray],
        min_area_ratio: float = 0.1
    ) -> List[dict]:
        """
        Identify which images contain floor plans (vs title pages, legends, etc).
        
        Simple heuristic: floor plans have more lines/edges.
        
        Args:
            images: List of page images
            min_area_ratio: Minimum ratio of edge pixels to classify as floor plan
        
        Returns:
            List of dicts with:
                - 'page_num': int
                - 'image': np.ndarray
                - 'is_floor_plan': bool
                - 'confidence': float
        """
        results = []
        
        for idx, img in enumerate(images):
            # Convert to grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            
            # Edge detection
            edges = cv2.Canny(gray, 50, 150)
            
            # Calculate edge density
            edge_ratio = np.sum(edges > 0) / edges.size
            
            # Simple heuristic: floor plans have >10% edge pixels
            is_floor_plan = edge_ratio > min_area_ratio
            confidence = min(edge_ratio / min_area_ratio, 1.0)
            
            results.append({
                'page_num': idx,
                'image': img,
                'is_floor_plan': is_floor_plan,
                'confidence': confidence,
                'edge_ratio': edge_ratio,
            })
        
        return results
    
    def preprocess_image(
        self,
        image: np.ndarray,
        target_size: Optional[Tuple[int, int]] = None,
        enhance: bool = True
    ) -> np.ndarray:
        """
        Preprocess floor plan image for model input.
        
        Args:
            image: Input image (H, W, 3)
            target_size: Target size (H, W), None to keep original
            enhance: Whether to apply image enhancement
        
        Returns:
            Preprocessed image
        """
        img = image.copy()
        
        # Enhance contrast if requested
        if enhance:
            # Convert to LAB color space
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            
            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            
            # Merge back
            lab = cv2.merge([l, a, b])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        # Resize if needed
        if target_size:
            img = cv2.resize(img, target_size[::-1], interpolation=cv2.INTER_LINEAR)
        
        return img


def batch_process_pdfs(
    pdf_paths: List[str],
    output_dir: str,
    dpi: int = 300,
    detect_floor_plans: bool = True
) -> dict:
    """
    Batch process multiple PDF files.
    
    Args:
        pdf_paths: List of PDF file paths
        output_dir: Output directory for images
        dpi: Resolution for extraction
        detect_floor_plans: Whether to detect and filter floor plan pages
    
    Returns:
        Dictionary with processing results
    """
    processor = PDFProcessor(dpi=dpi)
    results = {
        'total_pdfs': len(pdf_paths),
        'total_pages': 0,
        'floor_plan_pages': 0,
        'files': []
    }
    
    for pdf_path in pdf_paths:
        print(f"\nProcessing: {pdf_path}")
        
        # Extract pages
        images = processor.extract_pages(
            pdf_path,
            output_dir=os.path.join(output_dir, os.path.basename(pdf_path).replace('.pdf', ''))
        )
        
        results['total_pages'] += len(images)
        
        # Detect floor plans if requested
        if detect_floor_plans:
            detections = processor.detect_floor_plans(images)
            floor_plan_count = sum(1 for d in detections if d['is_floor_plan'])
            results['floor_plan_pages'] += floor_plan_count
            
            results['files'].append({
                'pdf': pdf_path,
                'pages': len(images),
                'floor_plans': floor_plan_count,
                'detections': detections
            })
        else:
            results['files'].append({
                'pdf': pdf_path,
                'pages': len(images),
            })
    
    print(f"\n--- Processing Complete ---")
    print(f"Total PDFs: {results['total_pdfs']}")
    print(f"Total pages: {results['total_pages']}")
    if detect_floor_plans:
        print(f"Floor plan pages: {results['floor_plan_pages']}")
    
    return results


if __name__ == "__main__":
    # Test PDF processing
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python pdf_processor.py <pdf_file>")
        sys.exit(1)
    
    pdf_path = sys.argv[1]
    
    processor = PDFProcessor(dpi=300)
    images = processor.extract_pages(pdf_path, output_dir="output")
    
    print(f"Extracted {len(images)} pages")
    
    # Detect floor plans
    detections = processor.detect_floor_plans(images)
    for d in detections:
        status = "✓ Floor plan" if d['is_floor_plan'] else "✗ Not floor plan"
        print(f"Page {d['page_num']}: {status} (confidence: {d['confidence']:.2f})")
