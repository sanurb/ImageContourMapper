"""
Type definitions and data structures for contour mapping.

This module defines all custom types, protocols, and data classes
used throughout the application for type safety and clarity.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, TypeAlias

import numpy as np
from pydantic import BaseModel, Field, field_validator

# Core type aliases
ImageArray: TypeAlias = np.ndarray  # Shape: (H, W) or (H, W, 1), dtype: uint8 or float32
Contour: TypeAlias = list[tuple[float, float]]  # List of (x, y) coordinate pairs
Contours: TypeAlias = list[Contour]  # List of contours


class ProcessingParams(BaseModel):
    """
    Processing parameters with validation.

    This Pydantic model ensures all parameters are within valid ranges
    and provides clear error messages for invalid configurations.
    """

    sigma: float = Field(
        default=1.0,
        ge=0.0,
        le=10.0,
        description="Standard deviation for Gaussian smoothing"
    )

    sobel_ksize: int = Field(
        default=3,
        description="Kernel size for Sobel operator"
    )

    canny_low: int = Field(
        default=50,
        ge=0,
        le=255,
        description="Lower threshold for Canny edge detection"
    )

    canny_high: int = Field(
        default=150,
        ge=0,
        le=255,
        description="Upper threshold for Canny edge detection"
    )

    levels: list[int] = Field(
        default=[50, 100, 150, 200],
        min_length=1,
        description="Intensity levels for contour extraction"
    )

    downsample_for_preview: bool = Field(
        default=True,
        description="Whether to downsample large images for preview"
    )

    export_dpi: int = Field(
        default=300,
        gt=0,
        description="DPI for raster exports"
    )

    export_quality: int = Field(
        default=95,
        ge=0,
        le=100,
        description="Quality for JPEG exports"
    )

    max_image_size_mb: int = Field(
        default=50,
        gt=0,
        description="Maximum image size in MB"
    )

    cache_max_size: int = Field(
        default=100,
        gt=0,
        description="Maximum number of cached results"
    )

    @field_validator('sobel_ksize')
    @classmethod
    def validate_sobel_ksize(cls, v: int) -> int:
        """Validate Sobel kernel size."""
        from .constants import VALID_SOBEL_SIZES
        if v not in VALID_SOBEL_SIZES:
            raise ValueError(f"sobel_ksize must be one of {VALID_SOBEL_SIZES}")
        return v

    @field_validator('levels')
    @classmethod
    def validate_levels(cls, v: list[int]) -> list[int]:
        """Validate contour levels."""
        if not v:
            raise ValueError("levels cannot be empty")

        for level in v:
            if not (0 <= level <= 255):
                raise ValueError(f"All levels must be between 0 and 255, got {level}")

        # Remove duplicates and sort
        return sorted(list(set(v)))

    @field_validator('canny_high')
    @classmethod
    def validate_canny_thresholds(cls, v: int, info: Any) -> int:
        """Validate that canny_high > canny_low."""
        if 'canny_low' in info.data:
            canny_low = info.data['canny_low']
            if v <= canny_low:
                raise ValueError(f"canny_high ({v}) must be greater than canny_low ({canny_low})")
        return v

    def to_cache_key(self) -> tuple[Any, ...]:
        """
        Convert parameters to a hashable tuple for caching.

        Returns:
            Tuple representation suitable for cache keys
        """
        return (
            self.sigma,
            self.sobel_ksize,
            self.canny_low,
            self.canny_high,
            tuple(self.levels),
            self.downsample_for_preview,
        )


@dataclass
class ExportBundle:
    """Bundle of export paths and metadata."""

    png_path: Path | None = None
    svg_path: Path | None = None
    json_path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def has_exports(self) -> bool:
        """Check if any export paths are set."""
        return any([self.png_path, self.svg_path, self.json_path])


@dataclass
class ProcessingResult:
    """Result of the complete processing pipeline."""

    # Original and processed images
    original: ImageArray
    smoothed: ImageArray
    gradient_x: ImageArray
    gradient_y: ImageArray
    gradient_magnitude: ImageArray
    gradient_direction: ImageArray
    edges: ImageArray

    # Extracted contours
    contours_by_level: dict[int, Contours]

    # Processing parameters used
    params: ProcessingParams

    # Metadata
    image_shape: tuple[int, int]
    processing_time_ms: float

    @property
    def total_contours(self) -> int:
        """Total number of contours across all levels."""
        return sum(len(contours) for contours in self.contours_by_level.values())

    @property
    def contour_counts_by_level(self) -> dict[int, int]:
        """Number of contours for each level."""
        return {level: len(contours) for level, contours in self.contours_by_level.items()}


@dataclass
class ImageMetadata:
    """Metadata about an image."""

    width: int
    height: int
    dtype: str
    size_mb: float
    min_intensity: float
    max_intensity: float
    mean_intensity: float
    std_intensity: float

    @classmethod
    def from_array(cls, image: ImageArray) -> "ImageMetadata":
        """Create metadata from a numpy array."""
        height, width = image.shape[:2]
        size_mb = image.nbytes / (1024 * 1024)

        return cls(
            width=width,
            height=height,
            dtype=str(image.dtype),
            size_mb=size_mb,
            min_intensity=float(image.min()),
            max_intensity=float(image.max()),
            mean_intensity=float(image.mean()),
            std_intensity=float(image.std()),
        )


class ImageProcessor(Protocol):
    """Protocol for image processing functions."""

    def __call__(self, image: ImageArray, **kwargs: Any) -> ImageArray:
        """Process an image and return the result."""
        ...


class ContourExtractor(Protocol):
    """Protocol for contour extraction functions."""

    def __call__(self, image: ImageArray, levels: list[int]) -> dict[int, Contours]:
        """Extract contours from an image at specified levels."""
        ...


class Exporter(Protocol):
    """Protocol for export functions."""

    def __call__(self, data: Any, path: Path, **kwargs: Any) -> None:
        """Export data to a file."""
        ...


# Cache key type for processing results
CacheKey: TypeAlias = tuple[str, tuple[Any, ...]]  # (image_hash, params_tuple)


# JSON schema types for export
JsonContourPoint: TypeAlias = dict[str, float]  # {"x": float, "y": float}
JsonContour: TypeAlias = dict[str, Any]  # {"level": int, "points": list[JsonContourPoint]}
JsonExport: TypeAlias = dict[str, Any]  # Complete JSON export structure
