"""
Gaussian smoothing operations for image preprocessing.

This module provides robust Gaussian blur implementation with proper
dtype handling and parameter validation.
"""

import cv2
import numpy as np

from ..errors import InvalidImageError, SmoothingError
from ..types import ImageArray


def gaussian_blur(image: ImageArray, sigma: float) -> ImageArray:
    """
    Apply Gaussian smoothing to an image.

    Args:
        image: Input grayscale image (H, W) as uint8 or float32
        sigma: Standard deviation for Gaussian kernel (>= 0.0)

    Returns:
        Smoothed image with same dtype as input

    Raises:
        InvalidImageError: If image is invalid
        SmoothingError: If smoothing operation fails
        ValueError: If sigma is negative
    """
    if sigma < 0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")

    # Validate input image
    if image.size == 0:
        raise InvalidImageError("Cannot smooth empty image")

    if image.ndim not in (2, 3):
        raise InvalidImageError(f"Expected 2D or 3D image, got {image.ndim}D")

    # Handle grayscale conversion if needed
    if image.ndim == 3:
        if image.shape[2] == 1:
            image = image.squeeze(axis=2)
        else:
            raise InvalidImageError("Expected grayscale image, got multi-channel")

    # Handle no-smoothing case
    if sigma == 0:
        return image.copy()

    try:
        # Calculate kernel size (must be odd)
        # Rule of thumb: kernel size = 2 * ceil(3 * sigma) + 1
        kernel_size = int(2 * np.ceil(3 * sigma) + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1

        # Ensure minimum kernel size
        kernel_size = max(kernel_size, 3)

        # Store original dtype for conversion back
        original_dtype = image.dtype

        # Convert to float32 for processing if needed
        if image.dtype == np.uint8:
            work_image = image.astype(np.float32)
            scale_factor = 255.0
        else:
            work_image = image.astype(np.float32)
            scale_factor = 1.0

        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(
            work_image,
            (kernel_size, kernel_size),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT_101
        )

        # Convert back to original dtype
        if original_dtype == np.uint8:
            # Ensure values are in valid range and convert
            blurred = np.clip(blurred, 0, scale_factor)
            result = blurred.astype(np.uint8)
        else:
            result = blurred.astype(original_dtype)

        return result

    except cv2.error as e:
        raise SmoothingError(f"OpenCV error during Gaussian blur: {e}") from e
    except Exception as e:
        raise SmoothingError(f"Unexpected error during smoothing: {e}") from e


def validate_smoothing_params(sigma: float) -> None:
    """
    Validate parameters for Gaussian smoothing.

    Args:
        sigma: Standard deviation parameter

    Raises:
        ValueError: If parameters are invalid
    """
    from ..constants import MAX_SIGMA, MIN_SIGMA

    if not (MIN_SIGMA <= sigma <= MAX_SIGMA):
        raise ValueError(f"sigma must be between {MIN_SIGMA} and {MAX_SIGMA}, got {sigma}")


def estimate_kernel_size(sigma: float) -> int:
    """
    Estimate appropriate kernel size for given sigma.

    Args:
        sigma: Standard deviation

    Returns:
        Odd kernel size suitable for the given sigma
    """
    if sigma == 0:
        return 1

    # Rule of thumb: 6*sigma captures 99.7% of the Gaussian
    kernel_size = int(2 * np.ceil(3 * sigma) + 1)

    # Ensure odd and minimum size
    if kernel_size % 2 == 0:
        kernel_size += 1

    return max(kernel_size, 3)
