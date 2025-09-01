"""
Constants and default values for contour mapping.

This module centralizes all configuration constants, default parameters,
and magic numbers used throughout the application.
"""

from typing import Final

# Processing defaults
DEFAULT_SIGMA: Final[float] = 1.0
DEFAULT_SOBEL_KSIZE: Final[int] = 3
DEFAULT_CANNY_LOW: Final[int] = 50
DEFAULT_CANNY_HIGH: Final[int] = 150
DEFAULT_LEVELS: Final[list[int]] = [50, 100, 150, 200]

# UI and preview settings
PREVIEW_MAX_SIDE: Final[int] = 800  # Maximum dimension for UI preview
MIN_CONTOUR_AREA: Final[float] = 10.0  # Minimum contour area to keep
DOWNSAMPLE_THRESHOLD: Final[int] = 1000  # Downsample images larger than this

# Export settings
EXPORT_DPI: Final[int] = 300
EXPORT_QUALITY: Final[int] = 95
JSON_SCHEMA_VERSION: Final[str] = "1.0"

# Processing limits
MAX_IMAGE_SIZE_MB: Final[int] = 50
MAX_IMAGE_DIMENSION: Final[int] = 4096
CACHE_MAX_SIZE: Final[int] = 100

# Validation bounds
MIN_SIGMA: Final[float] = 0.0
MAX_SIGMA: Final[float] = 10.0
VALID_SOBEL_SIZES: Final[tuple[int, ...]] = (3, 5, 7)
MIN_CANNY_THRESHOLD: Final[int] = 0
MAX_CANNY_THRESHOLD: Final[int] = 255
MIN_INTENSITY_LEVEL: Final[int] = 0
MAX_INTENSITY_LEVEL: Final[int] = 255

# Plotly visualization settings
PLOTLY_THEMES: Final[dict[str, str]] = {
    "light": "plotly_white",
    "dark": "plotly_dark",
    "default": "plotly",
}

# Color schemes for contour visualization
CONTOUR_COLORS: Final[list[str]] = [
    "#1f77b4",  # Blue
    "#ff7f0e",  # Orange
    "#2ca02c",  # Green
    "#d62728",  # Red
    "#9467bd",  # Purple
    "#8c564b",  # Brown
    "#e377c2",  # Pink
    "#7f7f7f",  # Gray
    "#bcbd22",  # Olive
    "#17becf",  # Cyan
]

# File extensions
SUPPORTED_IMAGE_EXTENSIONS: Final[tuple[str, ...]] = (
    ".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"
)
EXPORT_EXTENSIONS: Final[dict[str, str]] = {
    "png": ".png",
    "svg": ".svg",
    "json": ".json",
}

# UI component IDs (for Dash callbacks)
class ComponentIDs:
    """Centralized component IDs for Dash callbacks."""

    # Upload and image display
    UPLOAD_IMAGE: Final[str] = "upload-image"
    IMAGE_STORE: Final[str] = "image-store"
    IMAGE_PREVIEW: Final[str] = "image-preview"

    # Parameter controls
    SIGMA_SLIDER: Final[str] = "sigma-slider"
    SOBEL_KSIZE: Final[str] = "sobel-ksize"
    CANNY_LOW: Final[str] = "canny-low"
    CANNY_HIGH: Final[str] = "canny-high"
    CONTOUR_LEVELS: Final[str] = "contour-levels"

    # Toggle controls
    SHOW_EDGES: Final[str] = "show-edges"
    SHOW_GRADIENT: Final[str] = "show-gradient"
    DOWNSAMPLE_PREVIEW: Final[str] = "downsample-preview"

    # Visualization figures
    ORIGINAL_FIGURE: Final[str] = "original-figure"
    GRADIENT_FIGURE: Final[str] = "gradient-figure"
    EDGES_FIGURE: Final[str] = "edges-figure"
    OVERLAY_FIGURE: Final[str] = "overlay-figure"

    # Export buttons and downloads
    EXPORT_PNG_BTN: Final[str] = "export-png-btn"
    EXPORT_SVG_BTN: Final[str] = "export-svg-btn"
    EXPORT_JSON_BTN: Final[str] = "export-json-btn"
    DOWNLOAD_PNG: Final[str] = "download-png"
    DOWNLOAD_SVG: Final[str] = "download-svg"
    DOWNLOAD_JSON: Final[str] = "download-json"

    # Metadata display
    METADATA_PANEL: Final[str] = "metadata-panel"
    PROCESSING_STATUS: Final[str] = "processing-status"
