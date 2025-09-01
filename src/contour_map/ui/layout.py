"""
Dash UI layout components.

This module defines the web interface layout with all controls
and visualization areas for interactive contour mapping.
"""

import base64
from typing import Any, Dict, List

import dash_bootstrap_components as dbc
from dash import dcc, html

from ..constants import ComponentIDs, DEFAULT_LEVELS, VALID_SOBEL_SIZES


def create_layout() -> dbc.Container:
    """
    Create the main application layout.

    Returns:
        Dash Bootstrap Container with complete UI layout
    """
    return dbc.Container([
        # Header
        create_header(),

        html.Hr(),

        # Main content
        dbc.Row([
            # Left column - Controls
            dbc.Col([
                create_upload_section(),
                html.Br(),
                create_parameter_controls(),
                html.Br(),
                create_export_section(),
            ], width=4),

            # Right column - Visualization
            dbc.Col([
                create_visualization_tabs(),
            ], width=8),
        ]),

        # Footer
        html.Hr(),
        create_footer(),

        # Hidden storage components
        create_storage_components(),

    ], fluid=True)


def create_header() -> dbc.Row:
    """Create application header."""
    return dbc.Row([
        dbc.Col([
            html.H1("🎯 Interactive Contour Mapping", className="text-center mb-3"),
            html.P(
                "Upload an image and interactively explore contours, edges, and gradients with real-time parameter tuning.",
                className="text-center text-muted"
            ),
        ], width=12)
    ])


def create_upload_section() -> dbc.Card:
    """Create image upload section."""
    return dbc.Card([
        dbc.CardHeader(html.H5("📁 Image Upload", className="mb-0")),
        dbc.CardBody([
            dcc.Upload(
                id=ComponentIDs.UPLOAD_IMAGE,
                children=html.Div([
                    html.I(className="fas fa-cloud-upload-alt fa-3x mb-3"),
                    html.H5("Drag & Drop or Click to Upload"),
                    html.P("Supported formats: PNG, JPG, JPEG, BMP, TIFF", className="text-muted small"),
                ], className="text-center"),
                style={
                    'width': '100%',
                    'height': '120px',
                    'lineHeight': '120px',
                    'borderWidth': '2px',
                    'borderStyle': 'dashed',
                    'borderRadius': '10px',
                    'borderColor': '#cccccc',
                    'textAlign': 'center',
                    'backgroundColor': '#fafafa'
                },
                multiple=False
            ),

            html.Div(id=ComponentIDs.IMAGE_PREVIEW, className="mt-3"),

            # Image metadata
            html.Div(id=ComponentIDs.METADATA_PANEL, className="mt-3"),
        ])
    ], className="mb-3")


def create_parameter_controls() -> dbc.Card:
    """Create processing parameter controls."""
    return dbc.Card([
        dbc.CardHeader(html.H5("⚙️ Processing Parameters", className="mb-0")),
        dbc.CardBody([
            # Gaussian Smoothing
            html.Label("Gaussian Smoothing (σ)", className="fw-bold"),
            dcc.Slider(
                id=ComponentIDs.SIGMA_SLIDER,
                min=0.0,
                max=5.0,
                step=0.1,
                value=1.0,
                marks={i: str(i) for i in range(6)},
                tooltip={"placement": "bottom", "always_visible": True}
            ),
            html.Small("Higher values = more smoothing", className="text-muted"),

            html.Hr(),

            # Sobel Kernel Size
            html.Label("Sobel Kernel Size", className="fw-bold"),
            dbc.RadioItems(
                id=ComponentIDs.SOBEL_KSIZE,
                options=[{"label": str(size), "value": size} for size in VALID_SOBEL_SIZES],
                value=3,
                inline=True,
                className="mb-2"
            ),
            html.Small("Larger kernels detect gradients over wider neighborhoods", className="text-muted"),

            html.Hr(),

            # Canny Thresholds
            html.Label("Canny Edge Thresholds", className="fw-bold"),
            dcc.RangeSlider(
                id=ComponentIDs.CANNY_LOW,  # We'll use this for the range slider
                min=0,
                max=255,
                step=5,
                value=[50, 150],
                marks={i: str(i) for i in range(0, 256, 50)},
                tooltip={"placement": "bottom", "always_visible": True}
            ),
            html.Small("Lower threshold | Upper threshold", className="text-muted"),

            html.Hr(),

            # Contour Levels
            html.Label("Contour Levels", className="fw-bold"),
            dbc.InputGroup([
                dbc.Input(
                    id=ComponentIDs.CONTOUR_LEVELS,
                    type="text",
                    value=", ".join(map(str, DEFAULT_LEVELS)),
                    placeholder="e.g., 50, 100, 150, 200"
                ),
                dbc.Button("Reset", id="reset-levels-btn", color="outline-secondary", size="sm")
            ], className="mb-2"),
            html.Small("Comma-separated intensity values (0-255)", className="text-muted"),

            html.Hr(),

            # Display Options
            html.Label("Display Options", className="fw-bold"),
            dbc.Checklist(
                options=[
                    {"label": " Show Edges", "value": "edges"},
                    {"label": " Show Gradient", "value": "gradient"},
                    {"label": " Downsample Preview", "value": "downsample"},
                ],
                value=["downsample"],
                id=ComponentIDs.SHOW_EDGES,  # We'll use this for all checkboxes
                className="mb-2"
            ),
        ])
    ])


def create_export_section() -> dbc.Card:
    """Create export controls."""
    return dbc.Card([
        dbc.CardHeader(html.H5("💾 Export Results", className="mb-0")),
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    dbc.Button(
                        "📊 PNG",
                        id=ComponentIDs.EXPORT_PNG_BTN,
                        color="primary",
                        size="sm",
                        className="w-100 mb-2"
                    ),
                ], width=12),
                dbc.Col([
                    dbc.Button(
                        "🎨 SVG",
                        id=ComponentIDs.EXPORT_SVG_BTN,
                        color="success",
                        size="sm",
                        className="w-100 mb-2"
                    ),
                ], width=12),
                dbc.Col([
                    dbc.Button(
                        "📋 JSON",
                        id=ComponentIDs.EXPORT_JSON_BTN,
                        color="info",
                        size="sm",
                        className="w-100 mb-2"
                    ),
                ], width=12),
            ]),

            html.Div(id=ComponentIDs.PROCESSING_STATUS, className="mt-3"),
        ])
    ])


def create_visualization_tabs() -> dbc.Card:
    """Create enhanced visualization tabs with loading states."""
    return dbc.Card([
        dbc.CardHeader([
            dbc.Row([
                dbc.Col([
                    dbc.Tabs([
                        dbc.Tab(
                            label="📷 Original",
                            tab_id="original",
                            disabled=False
                        ),
                        dbc.Tab(
                            label="📈 Gradient",
                            tab_id="gradient",
                            disabled=False
                        ),
                        dbc.Tab(
                            label="🔍 Edges",
                            tab_id="edges",
                            disabled=False
                        ),
                        dbc.Tab(
                            label="🎯 Overlay",
                            tab_id="overlay",
                            disabled=False
                        ),
                        dbc.Tab(
                            label="📊 Comparison",
                            tab_id="comparison",
                            disabled=False
                        ),
                    ], id="visualization-tabs", active_tab="original")
                ], width=8),
                dbc.Col([
                    dbc.ButtonGroup([
                        dbc.Button(
                            "🔄",
                            id="refresh-viz-btn",
                            color="outline-primary",
                            size="sm",
                            title="Refresh visualization"
                        ),
                        dbc.Button(
                            "📐",
                            id="toggle-measurements-btn",
                            color="outline-secondary",
                            size="sm",
                            title="Toggle measurement tools"
                        ),
                    ], size="sm")
                ], width=4, className="text-end")
            ])
        ]),
        dbc.CardBody([
            # Main visualization area with loading wrapper
            dcc.Loading(
                id="visualization-loading",
                type="circle",
                children=[
                    html.Div(
                        id="visualization-content",
                        style={"min-height": "600px"}
                    )
                ]
            ),

            # Statistics and info panel
            html.Div(id="visualization-stats", className="mt-3")
        ])
    ])


def create_storage_components() -> html.Div:
    """Create hidden storage components for data persistence."""
    return html.Div([
        dcc.Store(id=ComponentIDs.IMAGE_STORE),
        dcc.Store(id="processing-results-store"),
        dcc.Store(id="current-params-store"),
        dcc.Download(id=ComponentIDs.DOWNLOAD_PNG),
        dcc.Download(id=ComponentIDs.DOWNLOAD_SVG),
        dcc.Download(id=ComponentIDs.DOWNLOAD_JSON),
    ])


def create_footer() -> dbc.Row:
    """Create application footer."""
    return dbc.Row([
        dbc.Col([
            html.P([
                "Built with ",
                html.A("Dash", href="https://dash.plotly.com/", target="_blank"),
                " & ",
                html.A("Plotly", href="https://plotly.com/", target="_blank"),
                " | ",
                html.A("View Source", href="#", target="_blank"),
            ], className="text-center text-muted small")
        ], width=12)
    ])


def create_image_preview(image_data: str, metadata: Dict[str, Any]) -> List[Any]:
    """
    Create image preview components.

    Args:
        image_data: Base64 encoded image data
        metadata: Image metadata

    Returns:
        List of Dash components
    """
    if not image_data:
        return []

    return [
        html.Img(
            src=image_data,
            style={
                'max-width': '100%',
                'max-height': '200px',
                'border-radius': '5px',
                'border': '1px solid #dee2e6'
            }
        ),
        html.Hr(),
        html.H6("Image Information:", className="fw-bold mt-3"),
        html.Ul([
            html.Li(f"Dimensions: {metadata.get('width', '?')} × {metadata.get('height', '?')} pixels"),
            html.Li(f"Format: {metadata.get('format', 'Unknown')}"),
            html.Li(f"Mode: {metadata.get('mode', 'Unknown')}"),
            html.Li(f"File Size: {metadata.get('file_size_mb', 0):.1f} MB"),
        ], className="small text-muted")
    ]


def create_processing_status(status: str, progress: float = 0) -> List[Any]:
    """
    Create processing status display.

    Args:
        status: Status message
        progress: Progress percentage (0-100)

    Returns:
        List of Dash components
    """
    if not status:
        return []

    components = [html.P(status, className="small mb-1")]

    if 0 < progress < 100:
        components.append(
            dbc.Progress(value=progress, className="mb-2", style={"height": "8px"})
        )

    return components


def parse_contour_levels(levels_str: str) -> List[int]:
    """
    Parse contour levels from string input.

    Args:
        levels_str: Comma-separated string of levels

    Returns:
        List of valid integer levels
    """
    try:
        levels = []
        for level_str in levels_str.split(','):
            level = int(level_str.strip())
            if 0 <= level <= 255:
                levels.append(level)
        return sorted(list(set(levels)))  # Remove duplicates and sort
    except (ValueError, AttributeError):
        return DEFAULT_LEVELS


def encode_image_for_display(image_array) -> str:
    """
    Encode numpy image array for display in Dash.

    Args:
        image_array: Numpy array image

    Returns:
        Base64 encoded data URL
    """
    import io
    from PIL import Image
    import numpy as np

    # Convert to PIL Image
    if image_array.dtype != np.uint8:
        image_array = (image_array * 255).astype(np.uint8)

    pil_image = Image.fromarray(image_array, mode='L')

    # Encode as base64
    buffer = io.BytesIO()
    pil_image.save(buffer, format='PNG')
    encoded = base64.b64encode(buffer.getvalue()).decode()

    return f"data:image/png;base64,{encoded}"
