"""
Dash web interface for interactive contour mapping.

This package provides:
- Dash application factory
- UI layout components
- Callback functions for interactivity
- File upload and download handling
"""

from .app import create_app, get_server_config, run_app
from .callbacks import register_callbacks
from .layout import create_layout

__all__ = [
    "create_app",
    "run_app",
    "get_server_config",
    "create_layout",
    "register_callbacks",
]
