"""
Input/Output modules for contour mapping.

This package handles:
- Image reading and writing
- SVG export of contours
- JSON export of contour data
- Format validation and conversion
"""

from .export_json import contours_to_json
from .export_svg import contours_to_svg
from .image_io import read_grayscale, to_uint8, write_png

__all__ = [
    "read_grayscale",
    "to_uint8",
    "write_png",
    "contours_to_svg",
    "contours_to_json",
]
