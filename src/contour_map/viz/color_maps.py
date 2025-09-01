"""
Color mapping utilities for visualization.

This module provides color schemes and mapping functions
for consistent visualization across the application.
"""

import numpy as np
import plotly.colors as pc
from typing import List, Tuple

from ..constants import CONTOUR_COLORS, PLOTLY_THEMES
from ..types import ImageArray


def get_colormap(name: str) -> List[List[float]]:
    """
    Get a Plotly colorscale by name.

    Args:
        name: Colorscale name

    Returns:
        Plotly colorscale list
    """
    colorscales = {
        'gray': [[0, 'black'], [1, 'white']],
        'grayscale': [[0, 'black'], [1, 'white']],
        'viridis': pc.sequential.Viridis,
        'plasma': pc.sequential.Plasma,
        'inferno': pc.sequential.Inferno,
        'magma': pc.sequential.Magma,
        'turbo': pc.sequential.Turbo,
        'jet': [[0, 'blue'], [0.25, 'cyan'], [0.5, 'yellow'], [0.75, 'orange'], [1, 'red']],
    }

    return colorscales.get(name, colorscales['gray'])


def apply_colormap(image: ImageArray, colormap: str = 'gray') -> np.ndarray:
    """
    Apply a colormap to a grayscale image.

    Args:
        image: Input grayscale image
        colormap: Colormap name

    Returns:
        RGB image array
    """
    # Normalize image to [0, 1]
    if image.max() > 1:
        normalized = image.astype(np.float32) / 255.0
    else:
        normalized = image.astype(np.float32)

    # Apply colormap (simplified implementation)
    if colormap == 'gray' or colormap == 'grayscale':
        # Stack grayscale to create RGB
        return np.stack([normalized] * 3, axis=-1)

    elif colormap == 'jet':
        # Simple jet colormap implementation
        rgb = np.zeros((*normalized.shape, 3))

        # Blue to cyan
        mask = normalized < 0.25
        rgb[mask, 2] = 1.0
        rgb[mask, 1] = normalized[mask] * 4

        # Cyan to yellow
        mask = (normalized >= 0.25) & (normalized < 0.5)
        rgb[mask, 1] = 1.0
        rgb[mask, 2] = 1.0 - (normalized[mask] - 0.25) * 4

        # Yellow to orange
        mask = (normalized >= 0.5) & (normalized < 0.75)
        rgb[mask, 0] = (normalized[mask] - 0.5) * 4
        rgb[mask, 1] = 1.0

        # Orange to red
        mask = normalized >= 0.75
        rgb[mask, 0] = 1.0
        rgb[mask, 1] = 1.0 - (normalized[mask] - 0.75) * 4

        return rgb

    else:
        # Default to grayscale
        return np.stack([normalized] * 3, axis=-1)


def get_contour_colors(num_levels: int) -> List[str]:
    """
    Get a list of distinct colors for contour levels.

    Args:
        num_levels: Number of contour levels

    Returns:
        List of color strings
    """
    if num_levels <= len(CONTOUR_COLORS):
        return CONTOUR_COLORS[:num_levels]

    # If we need more colors, generate them using Plotly's qualitative palette
    extra_colors = pc.qualitative.Set3[:num_levels - len(CONTOUR_COLORS)]
    return CONTOUR_COLORS + extra_colors


def create_intensity_colorbar(min_val: float, max_val: float) -> dict:
    """
    Create a colorbar configuration for intensity values.

    Args:
        min_val: Minimum intensity value
        max_val: Maximum intensity value

    Returns:
        Plotly colorbar configuration dict
    """
    return {
        'title': 'Intensity',
        'titleside': 'right',
        'tickmode': 'linear',
        'tick0': min_val,
        'dtick': (max_val - min_val) / 5,
        'tickformat': '.0f'
    }


def create_gradient_colorbar(max_magnitude: float) -> dict:
    """
    Create a colorbar configuration for gradient magnitude.

    Args:
        max_magnitude: Maximum gradient magnitude

    Returns:
        Plotly colorbar configuration dict
    """
    return {
        'title': 'Gradient<br>Magnitude',
        'titleside': 'right',
        'tickmode': 'linear',
        'tick0': 0,
        'dtick': max_magnitude / 5,
        'tickformat': '.1f'
    }


def get_theme_colors(theme: str = 'light') -> dict:
    """
    Get color scheme for a specific theme.

    Args:
        theme: Theme name ('light', 'dark', 'default')

    Returns:
        Dictionary of theme colors
    """
    themes = {
        'light': {
            'background': 'white',
            'paper': 'white',
            'text': 'black',
            'grid': 'lightgray',
            'accent': '#1f77b4'
        },
        'dark': {
            'background': '#2f2f2f',
            'paper': '#3f3f3f',
            'text': 'white',
            'grid': '#5f5f5f',
            'accent': '#ff7f0e'
        },
        'default': {
            'background': 'white',
            'paper': 'white',
            'text': 'black',
            'grid': 'lightgray',
            'accent': '#1f77b4'
        }
    }

    return themes.get(theme, themes['default'])


def enhance_image_contrast(image: ImageArray, percentile_range: Tuple[float, float] = (2, 98)) -> ImageArray:
    """
    Enhance image contrast using percentile stretching.

    Args:
        image: Input image
        percentile_range: (low, high) percentiles for stretching

    Returns:
        Contrast-enhanced image
    """
    low_p, high_p = percentile_range

    # Calculate percentiles
    p_low = np.percentile(image, low_p)
    p_high = np.percentile(image, high_p)

    # Avoid division by zero
    if p_high <= p_low:
        return image

    # Stretch contrast
    enhanced = (image - p_low) / (p_high - p_low) * 255

    # Clip to valid range
    enhanced = np.clip(enhanced, 0, 255)

    return enhanced.astype(image.dtype)
