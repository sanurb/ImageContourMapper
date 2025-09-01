"""
Edge detection operations using Canny algorithm.

This module provides robust Canny edge detection with proper parameter
validation and error handling.
"""

import cv2
import numpy as np

from ..errors import EdgeDetectionError, InvalidImageError
from ..types import ImageArray


def canny_edges(image: ImageArray, low_threshold: int, high_threshold: int) -> ImageArray:
    """
    Apply Canny edge detection to an image.

    Args:
        image: Input grayscale image (H, W) as uint8 or float32
        low_threshold: Lower threshold for hysteresis (0-255)
        high_threshold: Upper threshold for hysteresis (0-255, > low_threshold)

    Returns:
        Binary edge map as uint8 (0 or 255)

    Raises:
        InvalidImageError: If image is invalid
        EdgeDetectionError: If edge detection fails
        ValueError: If thresholds are invalid
    """
    from ..constants import MAX_CANNY_THRESHOLD, MIN_CANNY_THRESHOLD

    # Validate thresholds
    if not (MIN_CANNY_THRESHOLD <= low_threshold <= MAX_CANNY_THRESHOLD):
        raise ValueError(f"low_threshold must be between {MIN_CANNY_THRESHOLD} and {MAX_CANNY_THRESHOLD}")

    if not (MIN_CANNY_THRESHOLD <= high_threshold <= MAX_CANNY_THRESHOLD):
        raise ValueError(f"high_threshold must be between {MIN_CANNY_THRESHOLD} and {MAX_CANNY_THRESHOLD}")

    if low_threshold >= high_threshold:
        raise ValueError(f"low_threshold ({low_threshold}) must be less than high_threshold ({high_threshold})")

    # Validate input image
    if image.size == 0:
        raise InvalidImageError("Cannot detect edges in empty image")

    if image.ndim not in (2, 3):
        raise InvalidImageError(f"Expected 2D or 3D image, got {image.ndim}D")

    # Handle grayscale conversion if needed
    if image.ndim == 3:
        if image.shape[2] == 1:
            image = image.squeeze(axis=2)
        else:
            raise InvalidImageError("Expected grayscale image, got multi-channel")

    try:
        # Convert to uint8 if needed (Canny expects uint8)
        if image.dtype != np.uint8:
            if image.dtype == np.float32:
                # Assume float32 is in [0, 1] or [0, 255] range
                if image.max() <= 1.0:
                    work_image = (image * 255).astype(np.uint8)
                else:
                    work_image = np.clip(image, 0, 255).astype(np.uint8)
            else:
                # Convert other dtypes to uint8
                work_image = cv2.convertScaleAbs(image)
        else:
            work_image = image

        # Apply Canny edge detection
        edges = cv2.Canny(
            work_image,
            threshold1=low_threshold,
            threshold2=high_threshold,
            apertureSize=3,  # Sobel kernel size
            L2gradient=False  # Use L1 gradient (faster)
        )

        return edges

    except cv2.error as e:
        raise EdgeDetectionError(f"OpenCV error during Canny edge detection: {e}") from e
    except Exception as e:
        raise EdgeDetectionError(f"Unexpected error during edge detection: {e}") from e


def auto_canny_thresholds(image: ImageArray, sigma: float = 0.33) -> tuple[int, int]:
    """
    Automatically determine Canny thresholds using Otsu's method.

    Args:
        image: Input grayscale image
        sigma: Factor for threshold computation (0.33 is common)

    Returns:
        Tuple of (low_threshold, high_threshold)

    Raises:
        EdgeDetectionError: If threshold computation fails
    """
    try:
        # Convert to uint8 if needed
        if image.dtype != np.uint8:
            if image.dtype == np.float32 and image.max() <= 1.0:
                work_image = (image * 255).astype(np.uint8)
            else:
                work_image = np.clip(image, 0, 255).astype(np.uint8)
        else:
            work_image = image

        # Compute median intensity
        median_intensity = np.median(work_image)

        # Compute thresholds
        low_threshold = int(max(0, (1.0 - sigma) * median_intensity))
        high_threshold = int(min(255, (1.0 + sigma) * median_intensity))

        # Ensure valid range
        low_threshold = max(1, low_threshold)
        high_threshold = min(254, high_threshold)

        # Ensure low < high
        if low_threshold >= high_threshold:
            high_threshold = low_threshold + 50
            if high_threshold > 255:
                high_threshold = 255
                low_threshold = 205

        return low_threshold, high_threshold

    except Exception as e:
        raise EdgeDetectionError(f"Error computing auto thresholds: {e}") from e


def validate_canny_params(low_threshold: int, high_threshold: int) -> None:
    """
    Validate Canny edge detection parameters.

    Args:
        low_threshold: Lower threshold
        high_threshold: Upper threshold

    Raises:
        ValueError: If parameters are invalid
    """
    from ..constants import MAX_CANNY_THRESHOLD, MIN_CANNY_THRESHOLD

    if not isinstance(low_threshold, int):
        raise ValueError(f"low_threshold must be int, got {type(low_threshold)}")

    if not isinstance(high_threshold, int):
        raise ValueError(f"high_threshold must be int, got {type(high_threshold)}")

    if not (MIN_CANNY_THRESHOLD <= low_threshold <= MAX_CANNY_THRESHOLD):
        raise ValueError(f"low_threshold must be between {MIN_CANNY_THRESHOLD} and {MAX_CANNY_THRESHOLD}")

    if not (MIN_CANNY_THRESHOLD <= high_threshold <= MAX_CANNY_THRESHOLD):
        raise ValueError(f"high_threshold must be between {MIN_CANNY_THRESHOLD} and {MAX_CANNY_THRESHOLD}")

    if low_threshold >= high_threshold:
        raise ValueError("low_threshold must be less than high_threshold")


def edge_statistics(edges: ImageArray) -> dict[str, float]:
    """
    Compute statistics about detected edges.

    Args:
        edges: Binary edge image (0 or 255)

    Returns:
        Dictionary with edge statistics
    """
    if edges.size == 0:
        return {"edge_pixels": 0, "edge_density": 0.0, "total_pixels": 0}

    # Count edge pixels (assuming 255 = edge, 0 = no edge)
    edge_pixels = np.sum(edges > 0)
    total_pixels = edges.size
    edge_density = edge_pixels / total_pixels if total_pixels > 0 else 0.0

    return {
        "edge_pixels": int(edge_pixels),
        "edge_density": float(edge_density),
        "total_pixels": int(total_pixels),
    }


def morphological_edge_cleanup(edges: ImageArray,
                             remove_small_objects: bool = True,
                             min_object_size: int = 10) -> ImageArray:
    """
    Clean up edge detection results using morphological operations.

    Args:
        edges: Binary edge image
        remove_small_objects: Whether to remove small connected components
        min_object_size: Minimum size for connected components to keep

    Returns:
        Cleaned edge image

    Raises:
        EdgeDetectionError: If cleanup fails
    """
    try:
        result = edges.copy()

        if remove_small_objects and min_object_size > 0:
            # Find connected components
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                result, connectivity=8
            )

            # Remove small components
            for label in range(1, num_labels):  # Skip background (label 0)
                area = stats[label, cv2.CC_STAT_AREA]
                if area < min_object_size:
                    result[labels == label] = 0

        return result

    except Exception as e:
        raise EdgeDetectionError(f"Error in morphological cleanup: {e}") from e
