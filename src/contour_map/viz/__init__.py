"""
Visualization modules for Plotly figures.

This package provides Plotly figure generation for:
- Original images
- Gradient magnitude visualization
- Edge detection results
- Contour overlays
- Color mapping utilities
"""

from .figures import (
    add_measurement_tools,
    create_contour_statistics_table,
    create_empty_figure,
    create_intensity_histogram,
    create_loading_figure,
    enhance_figure_performance,
    figure_comparison,
    figure_edges,
    figure_gradient,
    figure_original,
    figure_overlay,
)
from .color_maps import (
    apply_colormap,
    create_gradient_colorbar,
    create_intensity_colorbar,
    enhance_image_contrast,
    get_colormap,
    get_contour_colors,
    get_theme_colors,
)

__all__ = [
    "figure_original",
    "figure_gradient",
    "figure_edges",
    "figure_overlay",
    "figure_comparison",
    "create_empty_figure",
    "create_loading_figure",
    "create_contour_statistics_table",
    "create_intensity_histogram",
    "enhance_figure_performance",
    "add_measurement_tools",
    "get_colormap",
    "apply_colormap",
    "get_contour_colors",
    "create_intensity_colorbar",
    "create_gradient_colorbar",
    "get_theme_colors",
    "enhance_image_contrast",
]
