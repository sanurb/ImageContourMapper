"""
Image input/output operations.

This module provides robust image reading and writing with proper
format validation, dtype conversion, and error handling.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..errors import InvalidImageError, InvalidImageFormatError, PNGExportError
from ..types import ImageArray


def read_grayscale(path: Path) -> ImageArray:
    """
    Read an image file and convert to grayscale.

    Args:
        path: Path to image file

    Returns:
        Grayscale image as uint8 array (H, W)

    Raises:
        InvalidImageError: If image cannot be read or is invalid
        InvalidImageFormatError: If image format is not supported
    """
    from ..constants import MAX_IMAGE_DIMENSION, MAX_IMAGE_SIZE_MB, SUPPORTED_IMAGE_EXTENSIONS

    if not path.exists():
        raise InvalidImageError(f"Image file does not exist: {path}")

    # Check file extension
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise InvalidImageFormatError(
            f"Unsupported file extension: {path.suffix}",
            list(SUPPORTED_IMAGE_EXTENSIONS)
        )

    try:
        # Try reading with OpenCV first (handles most formats well)
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            # Fall back to PIL for formats OpenCV might not handle
            try:
                pil_image = Image.open(path)
                # Convert to grayscale if needed
                if pil_image.mode != 'L':
                    pil_image = pil_image.convert('L')
                image = np.array(pil_image)
            except Exception as pil_error:
                raise InvalidImageError(
                    f"Failed to read image with both OpenCV and PIL: {path}"
                ) from pil_error

        # Validate image
        if image.size == 0:
            raise InvalidImageError(f"Image is empty: {path}")

        if image.ndim != 2:
            raise InvalidImageError(f"Expected grayscale image, got {image.ndim}D array")

        height, width = image.shape

        # Check dimensions
        if height > MAX_IMAGE_DIMENSION or width > MAX_IMAGE_DIMENSION:
            raise InvalidImageError(
                f"Image too large: {width}x{height} exceeds {MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION}"
            )

        # Check file size
        size_mb = image.nbytes / (1024 * 1024)
        if size_mb > MAX_IMAGE_SIZE_MB:
            from ..errors import ImageTooLargeError
            raise ImageTooLargeError(size_mb, MAX_IMAGE_SIZE_MB)

        # Ensure uint8 dtype
        if image.dtype != np.uint8:
            image = to_uint8(image)

        return image

    except (InvalidImageError, InvalidImageFormatError, ImageTooLargeError):
        # Re-raise our custom errors
        raise
    except Exception as e:
        raise InvalidImageError(f"Unexpected error reading image: {path}") from e


def to_uint8(image: ImageArray) -> ImageArray:
    """
    Convert image to uint8 dtype with proper scaling.

    Args:
        image: Input image array

    Returns:
        Image as uint8 array

    Raises:
        InvalidImageError: If conversion fails
    """
    if image.size == 0:
        raise InvalidImageError("Cannot convert empty image")

    try:
        if image.dtype == np.uint8:
            return image.copy()

        # Handle different input dtypes
        if image.dtype == np.float32 or image.dtype == np.float64:
            # Check if values are in [0, 1] or [0, 255] range
            min_val, max_val = image.min(), image.max()

            if max_val <= 1.0 and min_val >= 0.0:
                # Assume [0, 1] range
                scaled = image * 255.0
            elif max_val <= 255.0 and min_val >= 0.0:
                # Assume [0, 255] range
                scaled = image
            else:
                # Normalize to [0, 255]
                if max_val > min_val:
                    scaled = (image - min_val) / (max_val - min_val) * 255.0
                else:
                    scaled = np.zeros_like(image)

            # Clip and convert
            return np.clip(scaled, 0, 255).astype(np.uint8)

        elif image.dtype in (np.uint16, np.int16, np.int32, np.uint32):
            # Scale from larger integer types
            max_val = image.max()
            if max_val > 255:
                scaled = (image.astype(np.float32) / max_val * 255.0)
                return np.clip(scaled, 0, 255).astype(np.uint8)
            else:
                return image.astype(np.uint8)

        else:
            # Use OpenCV's conversion as fallback
            return cv2.convertScaleAbs(image)

    except Exception as e:
        raise InvalidImageError(f"Failed to convert image to uint8: {e}") from e


def write_png(path: Path, image: ImageArray, quality: int = 95) -> None:
    """
    Write image to PNG file.

    Args:
        path: Output path
        image: Image array to write
        quality: PNG compression level (0-9, higher = better compression)

    Raises:
        PNGExportError: If writing fails
    """
    try:
        # Ensure output directory exists
        path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to uint8 if needed
        if image.dtype != np.uint8:
            write_image = to_uint8(image)
        else:
            write_image = image

        # Validate image
        if write_image.size == 0:
            raise PNGExportError(str(path), "Cannot write empty image")

        if write_image.ndim not in (2, 3):
            raise PNGExportError(str(path), f"Invalid image dimensions: {write_image.ndim}")

        # Write with OpenCV (handles PNG compression well)
        # PNG compression level: 0-9 (0 = no compression, 9 = max compression)
        compression_level = max(0, min(9, 9 - quality // 10))

        success = cv2.imwrite(
            str(path),
            write_image,
            [cv2.IMWRITE_PNG_COMPRESSION, compression_level]
        )

        if not success:
            raise PNGExportError(str(path), "OpenCV failed to write PNG")

    except PNGExportError:
        raise
    except Exception as e:
        raise PNGExportError(str(path), f"Unexpected error: {e}") from e


def validate_image_file(path: Path) -> dict[str, any]:
    """
    Validate an image file and return metadata without fully loading it.

    Args:
        path: Path to image file

    Returns:
        Dictionary with image metadata

    Raises:
        InvalidImageError: If image is invalid
    """
    if not path.exists():
        raise InvalidImageError(f"Image file does not exist: {path}")

    try:
        # Get file size
        file_size_bytes = path.stat().st_size
        file_size_mb = file_size_bytes / (1024 * 1024)

        # Try to read image header with PIL (faster than loading full image)
        with Image.open(path) as pil_image:
            width, height = pil_image.size
            mode = pil_image.mode
            format_name = pil_image.format

        # Estimate memory size
        if mode == 'L':  # Grayscale
            channels = 1
        elif mode == 'RGB':
            channels = 3
        elif mode == 'RGBA':
            channels = 4
        else:
            channels = len(mode) if isinstance(mode, str) else 3

        memory_size_mb = (width * height * channels) / (1024 * 1024)

        return {
            "width": width,
            "height": height,
            "mode": mode,
            "format": format_name,
            "file_size_mb": file_size_mb,
            "memory_size_mb": memory_size_mb,
            "is_grayscale": mode == 'L',
        }

    except Exception as e:
        raise InvalidImageError(f"Failed to validate image: {path}") from e


def downsample_image(image: ImageArray, max_dimension: int) -> ImageArray:
    """
    Downsample image to fit within maximum dimension while preserving aspect ratio.

    Args:
        image: Input image
        max_dimension: Maximum width or height

    Returns:
        Downsampled image

    Raises:
        InvalidImageError: If downsampling fails
    """
    if image.size == 0:
        raise InvalidImageError("Cannot downsample empty image")

    height, width = image.shape[:2]

    # Check if downsampling is needed
    if max(height, width) <= max_dimension:
        return image.copy()

    try:
        # Calculate new dimensions
        if height > width:
            new_height = max_dimension
            new_width = int(width * max_dimension / height)
        else:
            new_width = max_dimension
            new_height = int(height * max_dimension / width)

        # Ensure minimum size
        new_width = max(1, new_width)
        new_height = max(1, new_height)

        # Resize using OpenCV
        downsampled = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA  # Good for downsampling
        )

        return downsampled

    except Exception as e:
        raise InvalidImageError(f"Failed to downsample image: {e}") from e


def get_image_hash(image: ImageArray) -> str:
    """
    Compute a hash of the image for caching purposes.

    Args:
        image: Input image

    Returns:
        Hexadecimal hash string
    """
    import hashlib

    # Create hash from image data
    hasher = hashlib.md5()
    hasher.update(image.tobytes())
    hasher.update(str(image.shape).encode())
    hasher.update(str(image.dtype).encode())

    return hasher.hexdigest()
