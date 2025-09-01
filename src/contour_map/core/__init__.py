"""
Core image processing modules for contour mapping.

This package contains the fundamental image processing operations:
- Gaussian smoothing
- Gradient computation (Sobel)
- Edge detection (Canny)
- Contour extraction (level sets)
"""

from .contours import extract_isocontours
from .edges import canny_edges
from .gradients import grad_mag_dir, sobel_gradients
from .smoothing import gaussian_blur

__all__ = [
    "gaussian_blur",
    "sobel_gradients",
    "grad_mag_dir",
    "canny_edges",
    "extract_isocontours",
]
