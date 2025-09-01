"""
Dash application factory and server setup.

This module creates and configures the Dash web application
for interactive contour mapping.
"""

import os
from pathlib import Path

# Configure matplotlib backend BEFORE any other imports
import matplotlib
matplotlib.use('Agg')  # Force non-interactive backend for web apps

import dash
import dash_bootstrap_components as dbc
from dash import html

from .callbacks import register_callbacks
from .layout import create_layout


def create_app(debug: bool = False) -> dash.Dash:
    """
    Create and configure the Dash application.

    Args:
        debug: Enable debug mode

    Returns:
        Configured Dash application
    """
    # Initialize Dash app with Bootstrap theme
    app = dash.Dash(
        __name__,
        external_stylesheets=[
            dbc.themes.BOOTSTRAP,
            "https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css"
        ],
        title="Interactive Contour Mapping",
        update_title="Processing...",
        suppress_callback_exceptions=True
    )

    # Set up the layout
    app.layout = create_layout()

    # Register all callbacks
    register_callbacks(app)

    return app


def run_app(
    debug: bool = False,
    host: str = "127.0.0.1",
    port: int = 8050,
    **kwargs
) -> None:
    """
    Run the Dash application.

    Args:
        debug: Enable debug mode
        host: Host address
        port: Port number
        **kwargs: Additional arguments for app.run_server()
    """
    app = create_app(debug=debug)

    print(f"🎯 Interactive Contour Mapping")
    print(f"🌐 Starting web server at http://{host}:{port}")
    print(f"📁 Upload an image to get started!")
    print(f"🔧 Debug mode: {'ON' if debug else 'OFF'}")

    app.run(
        debug=debug,
        host=host,
        port=port,
        **kwargs
    )


def get_server_config() -> dict:
    """
    Get server configuration from environment variables.

    Returns:
        Dictionary with server configuration
    """
    return {
        'host': os.getenv('DASH_HOST', '127.0.0.1'),
        'port': int(os.getenv('DASH_PORT', '8050')),
        'debug': os.getenv('DASH_DEBUG', 'false').lower() == 'true',
    }


if __name__ == "__main__":
    # Run with environment configuration
    config = get_server_config()
    run_app(**config)
