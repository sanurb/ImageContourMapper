"""
Interactive Contour Mapping and Edge Detection for Images.

A comprehensive toolkit for extracting and visualizing contours and edges from grayscale images,
with both interactive web interface and command-line batch processing capabilities.
"""

# Configure matplotlib backend immediately to prevent GUI issues
import matplotlib
matplotlib.use('Agg')

__version__ = "0.1.0"
__author__ = "ImageContourMapper"
__email__ = "dev@example.com"

from .constants import (
    DEFAULT_CANNY_HIGH,
    DEFAULT_CANNY_LOW,
    DEFAULT_SIGMA,
    DEFAULT_SOBEL_KSIZE,
    EXPORT_DPI,
    JSON_SCHEMA_VERSION,
    PREVIEW_MAX_SIDE,
)
from .types import Contour, Contours, ExportBundle, ImageArray, ProcessingParams

__all__ = [
    "__version__",
    "__author__",
    "__email__",
    # Constants
    "DEFAULT_SIGMA",
    "DEFAULT_SOBEL_KSIZE",
    "DEFAULT_CANNY_LOW",
    "DEFAULT_CANNY_HIGH",
    "PREVIEW_MAX_SIDE",
    "EXPORT_DPI",
    "JSON_SCHEMA_VERSION",
    # Types
    "ImageArray",
    "Contour",
    "Contours",
    "ProcessingParams",
    "ExportBundle",
]
