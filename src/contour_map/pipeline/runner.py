"""
Processing pipeline orchestration.

This module coordinates the complete image processing pipeline,
managing the flow from raw image to final contour extraction.
"""

import time
from typing import Any, Dict, Optional

from ..core import canny_edges, extract_isocontours, gaussian_blur, grad_mag_dir, sobel_gradients
from ..errors import ProcessingError
from ..io.image_io import downsample_image, get_image_hash
from ..types import ImageArray, ProcessingParams, ProcessingResult
from .caching import CacheManager, get_global_cache, make_cache_key


def process(
    image: ImageArray,
    params: ProcessingParams,
    include_intermediates: bool = True
) -> ProcessingResult:
    """
    Run complete processing pipeline on an image.

    Args:
        image: Input grayscale image
        params: Processing parameters
        include_intermediates: Whether to include intermediate processing steps

    Returns:
        Complete processing result

    Raises:
        ProcessingError: If any processing step fails
    """
    start_time = time.time()

    try:
        # Step 1: Gaussian smoothing
        if params.sigma > 0:
            smoothed = gaussian_blur(image, params.sigma)
        else:
            smoothed = image.copy()

        # Step 2: Sobel gradients
        grad_x, grad_y = sobel_gradients(smoothed, params.sobel_ksize)

        # Step 3: Gradient magnitude and direction
        grad_magnitude, grad_direction = grad_mag_dir(grad_x, grad_y)

        # Step 4: Canny edge detection
        edges = canny_edges(smoothed, params.canny_low, params.canny_high)

        # Step 5: Contour extraction
        contours_by_level = extract_isocontours(smoothed, params.levels)

        # Calculate processing time
        processing_time_ms = (time.time() - start_time) * 1000

        # Create result
        result = ProcessingResult(
            original=image,
            smoothed=smoothed,
            gradient_x=grad_x if include_intermediates else grad_x[:0, :0],  # Empty array to save memory
            gradient_y=grad_y if include_intermediates else grad_y[:0, :0],
            gradient_magnitude=grad_magnitude,
            gradient_direction=grad_direction if include_intermediates else grad_direction[:0, :0],
            edges=edges,
            contours_by_level=contours_by_level,
            params=params,
            image_shape=image.shape,
            processing_time_ms=processing_time_ms,
        )

        return result

    except Exception as e:
        raise ProcessingError("pipeline execution", str(e)) from e


def process_with_cache(
    image: ImageArray,
    params: ProcessingParams,
    cache_manager: Optional[CacheManager] = None,
    force_recompute: bool = False
) -> ProcessingResult:
    """
    Run processing pipeline with caching support.

    Args:
        image: Input grayscale image
        params: Processing parameters
        cache_manager: Cache manager to use (None for global cache)
        force_recompute: Whether to force recomputation even if cached

    Returns:
        Processing result (cached or newly computed)

    Raises:
        ProcessingError: If processing fails
    """
    if cache_manager is None:
        cache_manager = get_global_cache()

    # Create cache key
    cache_key = make_cache_key(image, params)

    # Check cache if not forcing recomputation
    if not force_recompute:
        cached_result = cache_manager.get_full_result(cache_key)
        if cached_result is not None:
            return cached_result

    # Process image
    result = process(image, params, include_intermediates=True)

    # Store in cache
    cache_manager.set_full_result(cache_key, result)

    return result


def process_preview(
    image: ImageArray,
    params: ProcessingParams,
    max_dimension: int = 800,
    cache_manager: Optional[CacheManager] = None
) -> ProcessingResult:
    """
    Process image for preview with downsampling.

    Args:
        image: Input grayscale image
        params: Processing parameters
        max_dimension: Maximum dimension for preview
        cache_manager: Cache manager to use

    Returns:
        Processing result for preview

    Raises:
        ProcessingError: If processing fails
    """
    if cache_manager is None:
        cache_manager = get_global_cache()

    # Downsample image if needed
    if params.downsample_for_preview:
        preview_image = downsample_image(image, max_dimension)
    else:
        preview_image = image

    # Create cache key for preview
    cache_key = make_cache_key(preview_image, params)

    # Check cache
    cached_result = cache_manager.get_preview_result(cache_key)
    if cached_result is not None:
        return cached_result

    # Process preview image (don't include all intermediates to save memory)
    result = process(preview_image, params, include_intermediates=False)

    # Store in preview cache
    cache_manager.set_preview_result(cache_key, result)

    return result


def validate_processing_inputs(image: ImageArray, params: ProcessingParams) -> None:
    """
    Validate inputs before processing.

    Args:
        image: Input image to validate
        params: Parameters to validate

    Raises:
        ProcessingError: If inputs are invalid
    """
    from ..errors import InvalidImageError

    try:
        # Validate image
        if image.size == 0:
            raise InvalidImageError("Cannot process empty image")

        if image.ndim not in (2, 3):
            raise InvalidImageError(f"Expected 2D or 3D image, got {image.ndim}D")

        # Additional validation is handled by ProcessingParams validation
        # and individual processing functions

    except Exception as e:
        raise ProcessingError("input validation", str(e)) from e


def create_processing_metadata(
    image: ImageArray,
    params: ProcessingParams,
    result: ProcessingResult
) -> Dict[str, Any]:
    """
    Create comprehensive metadata for processing result.

    Args:
        image: Original input image
        params: Processing parameters used
        result: Processing result

    Returns:
        Metadata dictionary
    """
    from ..types import ImageMetadata

    # Get image metadata
    img_metadata = ImageMetadata.from_array(image)

    # Build comprehensive metadata
    metadata = {
        # Image information
        "image_width": img_metadata.width,
        "image_height": img_metadata.height,
        "dtype": img_metadata.dtype,
        "size_mb": img_metadata.size_mb,
        "min_intensity": img_metadata.min_intensity,
        "max_intensity": img_metadata.max_intensity,
        "mean_intensity": img_metadata.mean_intensity,
        "std_intensity": img_metadata.std_intensity,

        # Processing parameters
        "sigma": params.sigma,
        "sobel_ksize": params.sobel_ksize,
        "canny_low": params.canny_low,
        "canny_high": params.canny_high,
        "levels": params.levels,
        "downsample_for_preview": params.downsample_for_preview,

        # Processing results
        "processing_time_ms": result.processing_time_ms,
        "total_contours": result.total_contours,
        "contour_counts_by_level": result.contour_counts_by_level,

        # Additional computed metrics
        "image_hash": get_image_hash(image),
        "cache_key": str(make_cache_key(image, params)),
    }

    return metadata


def batch_process(
    images: list[ImageArray],
    params_list: list[ProcessingParams],
    progress_callback: Optional[callable] = None
) -> list[ProcessingResult]:
    """
    Process multiple images in batch.

    Args:
        images: List of input images
        params_list: List of processing parameters (one per image)
        progress_callback: Optional callback for progress updates

    Returns:
        List of processing results

    Raises:
        ProcessingError: If batch processing fails
    """
    if len(images) != len(params_list):
        raise ProcessingError(
            "batch processing",
            f"Number of images ({len(images)}) must match number of parameter sets ({len(params_list)})"
        )

    results = []
    total_images = len(images)

    for i, (image, params) in enumerate(zip(images, params_list)):
        try:
            # Process image
            result = process_with_cache(image, params)
            results.append(result)

            # Call progress callback if provided
            if progress_callback:
                progress_callback(i + 1, total_images, result)

        except Exception as e:
            # For batch processing, we might want to continue with other images
            # rather than failing completely
            raise ProcessingError(f"batch processing image {i+1}", str(e)) from e

    return results


def estimate_processing_time(image: ImageArray, params: ProcessingParams) -> float:
    """
    Estimate processing time based on image size and parameters.

    Args:
        image: Input image
        params: Processing parameters

    Returns:
        Estimated processing time in seconds
    """
    # Very rough estimation based on image size and complexity
    height, width = image.shape
    pixel_count = height * width

    # Base time per megapixel (rough estimate)
    base_time_per_mp = 0.1  # seconds

    # Complexity factors
    complexity_factor = 1.0

    if params.sigma > 2.0:
        complexity_factor *= 1.2  # Larger blur kernels take more time

    if params.sobel_ksize > 3:
        complexity_factor *= 1.1  # Larger Sobel kernels

    if len(params.levels) > 5:
        complexity_factor *= 1.0 + (len(params.levels) - 5) * 0.1  # More contour levels

    # Calculate estimate
    megapixels = pixel_count / (1024 * 1024)
    estimated_time = megapixels * base_time_per_mp * complexity_factor

    return max(0.1, estimated_time)  # Minimum 0.1 seconds
