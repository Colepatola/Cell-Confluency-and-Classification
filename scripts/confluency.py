"""
Confluency calculation module.
Port of ccEstimate R algorithm to Python using OpenCV and NumPy.
"""

import cv2
import numpy as np
from typing import Tuple


def img_to_monochrome(img: np.ndarray, reduced_size: float = 0.8) -> np.ndarray:
    """
    Convert image to grayscale and crop to center region.
    
    Args:
        img: Input BGR image
        reduced_size: Fraction of image to keep (centered). Default 0.8 (80%)
        
    Returns:
        Cropped grayscale image
    """
    # Convert to grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    
    # Normalize to 0-1 range
    gray = gray.astype(np.float64) / 255.0
    
    # Crop to center region
    h, w = gray.shape
    margin_h = int(h * (1 - reduced_size) / 2)
    margin_w = int(w * (1 - reduced_size) / 2)
    
    cropped = gray[margin_h:h-margin_h, margin_w:w-margin_w]
    
    return cropped


def sharpen_edges(img: np.ndarray, sharpen_filter_size: int = 15) -> np.ndarray:
    """
    Apply diagonal sharpening filter.
    
    Creates a matrix with -1 on diagonals and center value that makes sum = -1
    (high-pass filter with edge enhancement).
    
    Args:
        img: Grayscale image (0-1 range)
        sharpen_filter_size: Size of the square filter matrix
        
    Returns:
        Sharpened image (0-1 range)
    """
    # Create sharpening kernel (matching R implementation)
    kernel = np.zeros((sharpen_filter_size, sharpen_filter_size), dtype=np.float64)
    
    for i in range(sharpen_filter_size):
        kernel[i, i] = -1
        kernel[i, sharpen_filter_size - i - 1] = -1
    
    # Center value: makes the filter a high-pass edge detector
    center = sharpen_filter_size // 2
    kernel[center, center] = -np.sum(kernel) - 1
    
    # Apply filter
    sharpened = cv2.filter2D(img, -1, kernel)
    
    # Clamp to 0-1 range
    sharpened = np.clip(sharpened, 0, 1)
    
    return sharpened


def enhance_contrast(img: np.ndarray, contrast: float = 2.0) -> np.ndarray:
    """
    Enhance image contrast by multiplying pixel values.
    
    Args:
        img: Grayscale image (0-1 range)
        contrast: Contrast multiplier
        
    Returns:
        Contrast-enhanced image (0-1 range)
    """
    enhanced = img * contrast
    enhanced = np.clip(enhanced, 0, 1)
    return enhanced


def to_binary(img: np.ndarray) -> np.ndarray:
    """
    Convert to binary image using adaptive threshold.
    
    Threshold is mean + 2 * std deviation.
    Pixels >= threshold become 1 (cells), others become 0 (background).
    
    Args:
        img: Grayscale image (0-1 range)
        
    Returns:
        Binary image (0 or 1)
    """
    img_mean = np.mean(img)
    img_std = np.std(img)
    threshold = img_mean + 2 * img_std
    
    binary = np.zeros_like(img)
    binary[(img >= threshold) | (img == 1)] = 1
    
    return binary


def dilate_image(img: np.ndarray, brush_size: int = 5) -> np.ndarray:
    """
    Apply morphological dilation with disc-shaped kernel.
    
    Args:
        img: Binary image
        brush_size: Diameter of disc kernel
        
    Returns:
        Dilated binary image
    """
    # Create disc-shaped kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (brush_size, brush_size))
    
    # Apply dilation
    dilated = cv2.dilate(img, kernel)
    
    return dilated


def analyze_random_spots(img: np.ndarray, spot_size: int = 50) -> int:
    """
    Analyze a random spot from the image.
    
    Args:
        img: Binary image
        spot_size: Size of random patch to sample
        
    Returns:
        1 if spot is >50% confluent, 0 otherwise
    """
    h, w = img.shape
    
    if h <= spot_size or w <= spot_size:
        # Image too small, analyze whole thing
        confluence = np.sum(img) / img.size
        return 1 if confluence > 0.5 else 0
    
    # Random starting position
    x0 = np.random.randint(0, h - spot_size)
    y0 = np.random.randint(0, w - spot_size)
    
    # Extract patch
    patch = img[x0:x0+spot_size, y0:y0+spot_size]
    
    # Calculate confluence of patch
    confluence = np.sum(patch) / patch.size
    
    return 1 if confluence > 0.5 else 0


def run_random_spots(img: np.ndarray, 
                     spot_size: int = 50, 
                     n_samples: int = 100) -> float:
    """
    Sample multiple random spots and calculate overall confluency.
    
    Args:
        img: Binary image
        spot_size: Size of each random patch
        n_samples: Number of random samples to take
        
    Returns:
        Confluency as fraction (0-1)
    """
    results = [analyze_random_spots(img, spot_size) for _ in range(n_samples)]
    confluence = sum(results) / n_samples
    return confluence


def calculate_confluency(image_path: str,
                         reduced_size: float = 0.8,
                         sharpen_filter_size: int = 15,
                         contrast: float = 2.0,
                         brush_size: int = 5,
                         spot_size: int = 50,
                         n_samples: int = 100) -> Tuple[float, np.ndarray]:
    """
    Calculate cell confluency from an image.
    
    This is the main entry point, matching the ccEstimate R function.
    
    Args:
        image_path: Path to input image
        reduced_size: Fraction of image to analyze (centered)
        sharpen_filter_size: Size of sharpening filter
        contrast: Contrast enhancement multiplier
        brush_size: Dilation brush size
        spot_size: Size of random sampling patches
        n_samples: Number of random samples
        
    Returns:
        Tuple of (confluency, processed_image)
        - confluency: Float 0-1
        - processed_image: Binary mask showing detected cells (uint8, 0-255)
    """
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    
    # Processing pipeline (matching R implementation)
    img_mono = img_to_monochrome(img, reduced_size)
    img_sharp = sharpen_edges(img_mono, sharpen_filter_size)
    img_enhanced = enhance_contrast(img_sharp, contrast)
    img_binary = to_binary(img_enhanced)
    img_dilated = dilate_image(img_binary, brush_size)
    
    # Calculate confluency
    confluency = run_random_spots(img_dilated, spot_size, n_samples)
    
    # Convert binary image to uint8 for saving (0-255)
    processed_image = (img_dilated * 255).astype(np.uint8)
    
    return confluency, processed_image
