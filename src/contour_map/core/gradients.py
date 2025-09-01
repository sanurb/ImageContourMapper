"""
Gradient computation using Sobel operators.

This module provides robust gradient computation with magnitude and direction
calculation, including proper dtype handling and parameter validation.
"""

import cv2
import numpy as np

from ..errors import GradientError, InvalidImageError
from ..types import ImageArray


def sobel_gradients(image: ImageArray, ksize: int = 3) -> tuple[ImageArray, ImageArray]:
    """
    Compute Sobel gradients in x and y directions.

    Args:
        image: Input grayscale image (H, W) as uint8 or float32
        ksize: Kernel size for Sobel operator (3, 5, or 7)

    Returns:
        Tuple of (gradient_x, gradient_y) as float32 arrays

    Raises:
        InvalidImageError: If image is invalid
        GradientError: If gradient computation fails
        ValueError: If ksize is invalid
    """
    from ..constants import VALID_SOBEL_SIZES

    if ksize not in VALID_SOBEL_SIZES:
        raise ValueError(f"ksize must be one of {VALID_SOBEL_SIZES}, got {ksize}")

    # Validate input image
    if image.size == 0:
        raise InvalidImageError("Cannot compute gradients of empty image")

    if image.ndim not in (2, 3):
        raise InvalidImageError(f"Expected 2D or 3D image, got {image.ndim}D")

    # Handle grayscale conversion if needed
    if image.ndim == 3:
        if image.shape[2] == 1:
            image = image.squeeze(axis=2)
        else:
            raise InvalidImageError("Expected grayscale image, got multi-channel")

    try:
        # Convert to float32 for gradient computation
        if image.dtype == np.uint8:
            work_image = image.astype(np.float32)
        else:
            work_image = image.astype(np.float32)

        # Compute Sobel gradients
        # cv2.Sobel returns float64 by default, we'll convert to float32
        grad_x = cv2.Sobel(
            work_image,
            cv2.CV_32F,  # Output depth
            1, 0,        # dx=1, dy=0 (x-direction)
            ksize=ksize,
            scale=1,
            delta=0,
            borderType=cv2.BORDER_DEFAULT
        )

        grad_y = cv2.Sobel(
            work_image,
            cv2.CV_32F,  # Output depth
            0, 1,        # dx=0, dy=1 (y-direction)
            ksize=ksize,
            scale=1,
            delta=0,
            borderType=cv2.BORDER_DEFAULT
        )

        return grad_x, grad_y

    except cv2.error as e:
        raise GradientError(f"OpenCV error during Sobel computation: {e}") from e
    except Exception as e:
        raise GradientError(f"Unexpected error during gradient computation: {e}") from e


def grad_mag_dir(grad_x: ImageArray, grad_y: ImageArray) -> tuple[ImageArray, ImageArray]:
    """
    Compute gradient magnitude and direction from x and y gradients.

    Args:
        grad_x: Gradient in x-direction (float32)
        grad_y: Gradient in y-direction (float32)

    Returns:
        Tuple of (magnitude, direction) as float32 arrays
        - magnitude: Normalized to [0, 255] for visualization
        - direction: In radians [-π, π]

    Raises:
        GradientError: If computation fails
        ValueError: If input shapes don't match
    """
    if grad_x.shape != grad_y.shape:
        raise ValueError(f"Gradient shapes must match: {grad_x.shape} vs {grad_y.shape}")

    if grad_x.size == 0 or grad_y.size == 0:
        raise GradientError("Cannot compute magnitude/direction of empty gradients")

    try:
        # Compute magnitude using L2 norm
        magnitude = np.sqrt(grad_x**2 + grad_y**2)

        # Compute direction using atan2
        direction = np.arctan2(grad_y, grad_x)

        # Normalize magnitude to [0, 255] for visualization
        if magnitude.max() > 0:
            magnitude_norm = (magnitude / magnitude.max() * 255).astype(np.float32)
        else:
            magnitude_norm = magnitude.astype(np.float32)

        return magnitude_norm, direction.astype(np.float32)

    except Exception as e:
        raise GradientError(f"Error computing magnitude/direction: {e}") from e


def compute_gradient_stats(grad_x: ImageArray, grad_y: ImageArray) -> dict[str, float]:
    """
    Compute statistics about gradient fields.

    Args:
        grad_x: Gradient in x-direction
        grad_y: Gradient in y-direction

    Returns:
        Dictionary with gradient statistics
    """
    magnitude = np.sqrt(grad_x**2 + grad_y**2)

    return {
        "mean_magnitude": float(magnitude.mean()),
        "max_magnitude": float(magnitude.max()),
        "std_magnitude": float(magnitude.std()),
        "mean_grad_x": float(grad_x.mean()),
        "mean_grad_y": float(grad_y.mean()),
        "std_grad_x": float(grad_x.std()),
        "std_grad_y": float(grad_y.std()),
    }


def non_maximum_suppression(magnitude: ImageArray, direction: ImageArray) -> ImageArray:
    """
    Apply non-maximum suppression to gradient magnitude.

    This is typically used as part of the Canny edge detection algorithm
    but can be useful for thinning gradient responses.

    Args:
        magnitude: Gradient magnitude
        direction: Gradient direction in radians

    Returns:
        Suppressed magnitude image

    Raises:
        GradientError: If suppression fails
    """
    if magnitude.shape != direction.shape:
        raise ValueError("Magnitude and direction shapes must match")

    try:
        # Convert direction to degrees and normalize to [0, 180)
        angle = np.rad2deg(direction) % 180

        # Create output array
        suppressed = np.zeros_like(magnitude)

        height, width = magnitude.shape

        # Apply non-maximum suppression
        for i in range(1, height - 1):
            for j in range(1, width - 1):
                current_angle = angle[i, j]
                current_mag = magnitude[i, j]

                # Determine neighbors based on gradient direction
                if (0 <= current_angle < 22.5) or (157.5 <= current_angle <= 180):
                    # Horizontal edge: compare with left and right neighbors
                    neighbors = [magnitude[i, j-1], magnitude[i, j+1]]
                elif 22.5 <= current_angle < 67.5:
                    # Diagonal edge (/): compare with diagonal neighbors
                    neighbors = [magnitude[i-1, j+1], magnitude[i+1, j-1]]
                elif 67.5 <= current_angle < 112.5:
                    # Vertical edge: compare with top and bottom neighbors
                    neighbors = [magnitude[i-1, j], magnitude[i+1, j]]
                else:  # 112.5 <= current_angle < 157.5
                    # Diagonal edge (\): compare with diagonal neighbors
                    neighbors = [magnitude[i-1, j-1], magnitude[i+1, j+1]]

                # Keep pixel only if it's a local maximum
                if current_mag >= max(neighbors):
                    suppressed[i, j] = current_mag

        return suppressed

    except Exception as e:
        raise GradientError(f"Error in non-maximum suppression: {e}") from e
