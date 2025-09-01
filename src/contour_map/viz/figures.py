"""
Enhanced Plotly figure generation for contour mapping visualization.

This module creates rich, interactive Plotly figures optimized for performance
and user experience, following the specified tab behavior requirements.
"""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..constants import CONTOUR_COLORS
from ..types import Contours, ImageArray


def figure_original(image: ImageArray, title: str = "📷 Original Image") -> go.Figure:
    """
    Create pixel-perfect reference visualization of the original image.

    Uses go.Image for optimal performance with large images and proper
    aspect ratio preservation.

    Args:
        image: Input grayscale image (H, W) uint8
        title: Figure title

    Returns:
        Interactive Plotly figure with hover information
    """
    # Convert to RGB for go.Image (requires 3 channels)
    if image.ndim == 2:
        # Stack grayscale to create RGB
        rgb_image = np.stack([image] * 3, axis=-1)
    else:
        rgb_image = image

    fig = go.Figure()

    # Use go.Image for pixel-perfect display
    fig.add_trace(
        go.Image(
            z=rgb_image,
            name="Original",
            hovertemplate="<b>Pixel Info</b><br>" +
                         "X: %{x}<br>" +
                         "Y: %{y}<br>" +
                         "Intensity: %{z}<br>" +
                         "<extra></extra>"
        )
    )

    fig.update_layout(
        title={
            'text': title,
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis=dict(
            title="X (pixels)",
            showgrid=False,
            zeroline=False,
            scaleanchor="y",
            scaleratio=1
        ),
        yaxis=dict(
            title="Y (pixels)",
            showgrid=False,
            zeroline=False,
            autorange='reversed'  # Image coordinates (top-left origin)
        ),
        width=700,
        height=600,
        margin=dict(l=50, r=50, t=80, b=50),
        showlegend=False,
        plot_bgcolor='white'
    )

    return fig


def figure_gradient(gradient_magnitude: ImageArray, title: str = "📈 Gradient Magnitude") -> go.Figure:
    """
    Create interactive heatmap of Sobel gradient magnitude.

    Highlights intensity changes and edge strength using viridis colorscale
    for optimal perceptual uniformity.

    Args:
        gradient_magnitude: Gradient magnitude array (H, W) float32
        title: Figure title

    Returns:
        Interactive Plotly figure with gradient visualization
    """
    fig = go.Figure()

    # Use px.imshow for better performance with large arrays
    fig = px.imshow(
        gradient_magnitude,
        color_continuous_scale='viridis',
        title=title,
        labels={'x': 'X (pixels)', 'y': 'Y (pixels)', 'color': 'Gradient Magnitude'},
        aspect='equal'
    )

    # Customize hover template
    fig.update_traces(
        hovertemplate="<b>Gradient Info</b><br>" +
                     "X: %{x}<br>" +
                     "Y: %{y}<br>" +
                     "Magnitude: %{z:.2f}<br>" +
                     "<extra></extra>"
    )

    fig.update_layout(
        title={
            'text': title,
            'x': 0.5,
            'xanchor': 'center'
        },
        width=700,
        height=600,
        margin=dict(l=50, r=50, t=80, b=50),
        coloraxis_colorbar=dict(
            title="Gradient<br>Magnitude",
            titleside="right",
            tickformat=".1f"
        )
    )

    return fig


def figure_edges(edges: ImageArray, title: str = "🔍 Canny Edges") -> go.Figure:
    """
    Create binary edge visualization with sharp contrast.

    Displays Canny edge detection results as a clean binary map
    with white edges on black background.

    Args:
        edges: Binary edge image (H, W) uint8 (0 or 255)
        title: Figure title

    Returns:
        Interactive Plotly figure with edge visualization
    """
    # Convert to binary (0 or 1) for cleaner visualization
    edge_binary = (edges > 0).astype(np.uint8)

    fig = px.imshow(
        edge_binary,
        color_continuous_scale=[[0, 'black'], [1, 'white']],
        title=title,
        labels={'x': 'X (pixels)', 'y': 'Y (pixels)', 'color': 'Edge'},
        aspect='equal'
    )

    # Customize hover template
    fig.update_traces(
        hovertemplate="<b>Edge Info</b><br>" +
                     "X: %{x}<br>" +
                     "Y: %{y}<br>" +
                     "Edge: %{customdata}<br>" +
                     "<extra></extra>",
        customdata=np.where(edge_binary, "Yes", "No")
    )

    fig.update_layout(
        title={
            'text': title,
            'x': 0.5,
            'xanchor': 'center'
        },
        width=700,
        height=600,
        margin=dict(l=50, r=50, t=80, b=50),
        coloraxis_colorbar=dict(
            title="Edge",
            titleside="right",
            tickvals=[0, 1],
            ticktext=["No", "Yes"]
        )
    )

    return fig


def figure_overlay(
    image: ImageArray,
    contours_by_level: dict[int, Contours],
    show_edges: bool = False,
    show_gradient: bool = False,
    edges: ImageArray | None = None,
    gradient: ImageArray | None = None,
    title: str = "🎯 Contour Overlay"
) -> go.Figure:
    """
    Create multi-layer overlay visualization with interactive toggles.

    Combines original image with colored contour lines and optional
    edge/gradient overlays for comprehensive analysis.

    Args:
        image: Original grayscale image
        contours_by_level: Dictionary of contours by intensity level
        show_edges: Whether to overlay edge points
        show_gradient: Whether to use gradient as background
        edges: Edge detection result (if show_edges=True)
        gradient: Gradient magnitude (if show_gradient=True)
        title: Figure title

    Returns:
        Multi-layer interactive Plotly figure
    """
    fig = go.Figure()

    # Base layer selection
    if show_gradient and gradient is not None:
        # Use gradient magnitude as background with reduced opacity
        fig.add_trace(
            go.Heatmap(
                z=gradient,
                colorscale='viridis',
                opacity=0.6,
                showscale=True,
                name="Gradient Background",
                colorbar=dict(
                    title="Gradient",
                    x=1.02,
                    len=0.5,
                    y=0.75
                ),
                hovertemplate="<b>Gradient</b><br>" +
                             "X: %{x}<br>" +
                             "Y: %{y}<br>" +
                             "Magnitude: %{z:.2f}<br>" +
                             "<extra></extra>"
            )
        )
    else:
        # Use original image as background
        if image.ndim == 2:
            rgb_image = np.stack([image] * 3, axis=-1)
        else:
            rgb_image = image

        fig.add_trace(
            go.Image(
                z=rgb_image,
                opacity=0.8,
                name="Original Background",
                hovertemplate="<b>Original</b><br>" +
                             "X: %{x}<br>" +
                             "Y: %{y}<br>" +
                             "Intensity: %{z}<br>" +
                             "<extra></extra>"
            )
        )

    # Edge overlay (as scatter points for performance)
    if show_edges and edges is not None:
        edge_y, edge_x = np.where(edges > 0)
        if len(edge_x) > 0:
            # Subsample edges for performance if too many points
            if len(edge_x) > 10000:
                indices = np.random.choice(len(edge_x), 10000, replace=False)
                edge_x = edge_x[indices]
                edge_y = edge_y[indices]

            fig.add_trace(
                go.Scattergl(  # Use WebGL for performance
                    x=edge_x,
                    y=edge_y,
                    mode='markers',
                    marker=dict(
                        size=2,
                        color='red',
                        opacity=0.7
                    ),
                    name="Canny Edges",
                    hovertemplate="<b>Edge Pixel</b><br>" +
                                 "X: %{x}<br>" +
                                 "Y: %{y}<br>" +
                                 "<extra></extra>"
                )
            )

    # Contour overlays with distinct colors per level
    color_idx = 0
    for level in sorted(contours_by_level.keys()):
        contours = contours_by_level[level]
        if not contours:
            continue

        color = CONTOUR_COLORS[color_idx % len(CONTOUR_COLORS)]

        # Combine all contours for this level into single trace for performance
        all_x = []
        all_y = []

        for contour in contours:
            if len(contour) < 2:
                continue

            x_coords = [point[0] for point in contour]
            y_coords = [point[1] for point in contour]

            # Close contour if not already closed
            if len(contour) > 2:
                first_point = contour[0]
                last_point = contour[-1]
                distance = ((last_point[0] - first_point[0])**2 + (last_point[1] - first_point[1])**2)**0.5
                if distance > 2.0:  # Not closed, close it
                    x_coords.append(first_point[0])
                    y_coords.append(first_point[1])

            # Add to combined arrays with None separator for multiple contours
            all_x.extend(x_coords + [None])
            all_y.extend(y_coords + [None])

        if all_x:  # Only add if we have data
            fig.add_trace(
                go.Scattergl(  # Use WebGL for performance
                    x=all_x,
                    y=all_y,
                    mode='lines',
                    line=dict(
                        color=color,
                        width=2.5
                    ),
                    name=f"Level {level}",
                    hovertemplate=f"<b>Contour Level {level}</b><br>" +
                                 "X: %{x:.1f}<br>" +
                                 "Y: %{y:.1f}<br>" +
                                 "<extra></extra>"
                )
            )

        color_idx += 1

    fig.update_layout(
        title={
            'text': title,
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis=dict(
            title="X (pixels)",
            showgrid=True,
            gridcolor='rgba(128,128,128,0.3)',
            scaleanchor="y",
            scaleratio=1
        ),
        yaxis=dict(
            title="Y (pixels)",
            showgrid=True,
            gridcolor='rgba(128,128,128,0.3)',
            autorange='reversed'
        ),
        width=800,
        height=700,
        margin=dict(l=50, r=150, t=80, b=50),
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.02,
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="rgba(0,0,0,0.2)",
            borderwidth=1
        ),
        plot_bgcolor='white'
    )

    return fig


def figure_comparison(
    original: ImageArray,
    gradient: ImageArray,
    edges: ImageArray,
    contours_by_level: dict[int, Contours],
    title: str = "📊 Processing Results Comparison"
) -> go.Figure:
    """
    Create synchronized 2x2 comparison grid with shared zoom/pan.

    Provides side-by-side analysis of all processing stages with
    coordinated interactions for efficient comparison.

    Args:
        original: Original image
        gradient: Gradient magnitude
        edges: Edge detection result
        contours_by_level: Contours by level
        title: Figure title

    Returns:
        Multi-subplot figure with synchronized interactions
    """
    # Create 2x2 subplot grid
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Original Image",
            "Gradient Magnitude",
            "Canny Edges",
            "Contour Overlay"
        ),
        specs=[
            [{"type": "xy"}, {"type": "xy"}],
            [{"type": "xy"}, {"type": "xy"}]
        ],
        horizontal_spacing=0.08,
        vertical_spacing=0.12
    )

    # 1. Original image (top-left)
    if original.ndim == 2:
        rgb_original = np.stack([original] * 3, axis=-1)
    else:
        rgb_original = original

    fig.add_trace(
        go.Image(z=rgb_original, name="Original"),
        row=1, col=1
    )

    # 2. Gradient magnitude (top-right)
    fig.add_trace(
        go.Heatmap(
            z=gradient,
            colorscale='viridis',
            showscale=False,
            name="Gradient",
            hovertemplate="Magnitude: %{z:.2f}<extra></extra>"
        ),
        row=1, col=2
    )

    # 3. Edges (bottom-left)
    edge_binary = (edges > 0).astype(int)
    fig.add_trace(
        go.Heatmap(
            z=edge_binary,
            colorscale=[[0, 'black'], [1, 'white']],
            showscale=False,
            name="Edges",
            hovertemplate="Edge: %{customdata}<extra></extra>",
            customdata=np.where(edge_binary, "Yes", "No")
        ),
        row=2, col=1
    )

    # 4. Contour overlay (bottom-right)
    # Base image
    fig.add_trace(
        go.Image(z=rgb_original, name="Base"),
        row=2, col=2
    )

    # Add contours
    color_idx = 0
    for level in sorted(contours_by_level.keys()):
        contours = contours_by_level[level]
        if not contours:
            continue

        color = CONTOUR_COLORS[color_idx % len(CONTOUR_COLORS)]

        # Combine contours for this level
        all_x, all_y = [], []
        for contour in contours:
            if len(contour) < 2:
                continue
            x_coords = [p[0] for p in contour]
            y_coords = [p[1] for p in contour]
            all_x.extend(x_coords + [None])
            all_y.extend(y_coords + [None])

        if all_x:
            fig.add_trace(
                go.Scatter(
                    x=all_x,
                    y=all_y,
                    mode='lines',
                    line=dict(color=color, width=1.5),
                    name=f"Level {level}",
                    showlegend=False,
                    hovertemplate=f"Level {level}<extra></extra>"
                ),
                row=2, col=2
            )

        color_idx += 1

    # Update subplot properties
    for row in [1, 2]:
        for col in [1, 2]:
            fig.update_xaxes(
                showgrid=False,
                zeroline=False,
                scaleanchor=f"y{'' if row==1 and col==1 else str((row-1)*2 + col)}",
                scaleratio=1,
                row=row, col=col
            )
            fig.update_yaxes(
                showgrid=False,
                zeroline=False,
                autorange='reversed',
                row=row, col=col
            )

    fig.update_layout(
        title={
            'text': title,
            'x': 0.5,
            'xanchor': 'center'
        },
        height=800,
        width=1000,
        margin=dict(l=50, r=50, t=100, b=50),
        showlegend=False
    )

    return fig


def create_empty_figure(message: str = "No data to display") -> go.Figure:
    """
    Create placeholder figure with instructional message.

    Args:
        message: Message to display

    Returns:
        Empty Plotly figure with message
    """
    fig = go.Figure()

    fig.add_annotation(
        x=0.5, y=0.5,
        xref="paper", yref="paper",
        text=message,
        showarrow=False,
        font=dict(size=18, color="gray"),
        xanchor="center",
        yanchor="middle"
    )

    fig.update_layout(
        xaxis=dict(
            showgrid=False,
            showticklabels=False,
            zeroline=False,
            range=[0, 1]
        ),
        yaxis=dict(
            showgrid=False,
            showticklabels=False,
            zeroline=False,
            range=[0, 1]
        ),
        plot_bgcolor='white',
        paper_bgcolor='white',
        width=700,
        height=500,
        margin=dict(l=20, r=20, t=40, b=20)
    )

    return fig


def create_loading_figure(message: str = "Processing...") -> go.Figure:
    """
    Create loading figure with spinner-like visualization.

    Args:
        message: Loading message

    Returns:
        Loading Plotly figure
    """
    fig = go.Figure()

    # Add loading animation using a simple circle
    theta = np.linspace(0, 2*np.pi, 100)
    x = np.cos(theta)
    y = np.sin(theta)

    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode='lines',
            line=dict(color='lightblue', width=3),
            showlegend=False,
            hoverinfo='skip'
        )
    )

    fig.add_annotation(
        x=0, y=0,
        text=message,
        showarrow=False,
        font=dict(size=16, color="darkblue"),
        xanchor="center",
        yanchor="middle"
    )

    fig.update_layout(
        xaxis=dict(
            showgrid=False,
            showticklabels=False,
            zeroline=False,
            range=[-1.5, 1.5]
        ),
        yaxis=dict(
            showgrid=False,
            showticklabels=False,
            zeroline=False,
            range=[-1.5, 1.5],
            scaleanchor="x",
            scaleratio=1
        ),
        plot_bgcolor='white',
        paper_bgcolor='white',
        width=700,
        height=500,
        margin=dict(l=20, r=20, t=40, b=20)
    )

    return fig


def enhance_figure_performance(fig: go.Figure) -> go.Figure:
    """
    Optimize figure for better performance with large datasets.

    Args:
        fig: Input Plotly figure

    Returns:
        Performance-optimized figure
    """
    # Enable WebGL rendering for scatter plots
    for trace in fig.data:
        if isinstance(trace, go.Scatter) and len(trace.x or []) > 1000:
            # Convert to Scattergl for better performance
            trace.update(type='scattergl')

    # Optimize layout for performance
    fig.update_layout(
        # Disable unnecessary features for large datasets
        dragmode='pan',  # Default to pan mode
        selectdirection='diagonal',
        # Enable efficient rendering
        uirevision='constant'  # Preserve UI state across updates
    )

    return fig


def create_contour_statistics_table(contours_by_level: dict[int, Contours]) -> go.Figure:
    """
    Create a table figure showing contour statistics.

    Args:
        contours_by_level: Dictionary of contours by level

    Returns:
        Plotly table figure with statistics
    """
    from ..core.contours import contour_statistics

    stats = contour_statistics(contours_by_level)

    # Prepare table data
    headers = ["Level", "Count", "Total Area", "Mean Area", "Total Perimeter", "Mean Perimeter"]

    table_data = []
    for level in sorted(contours_by_level.keys()):
        level_stats = stats["contours_by_level"].get(level, {})
        table_data.append([
            str(level),
            str(level_stats.get("count", 0)),
            f"{level_stats.get('total_area', 0):.1f}",
            f"{level_stats.get('mean_area', 0):.1f}",
            f"{level_stats.get('total_perimeter', 0):.1f}",
            f"{level_stats.get('mean_perimeter', 0):.1f}"
        ])

    # Add overall statistics
    table_data.append([
        "TOTAL",
        str(stats["total_contours"]),
        f"{stats.get('total_area', 0):.1f}",
        f"{stats.get('mean_area', 0):.1f}",
        f"{stats.get('total_perimeter', 0):.1f}",
        f"{stats.get('mean_perimeter', 0):.1f}"
    ])

    fig = go.Figure(data=[go.Table(
        header=dict(
            values=headers,
            fill_color='lightblue',
            align='center',
            font=dict(size=12, color='black')
        ),
        cells=dict(
            values=list(zip(*table_data)),
            fill_color='white',
            align='center',
            font=dict(size=11)
        )
    )])

    fig.update_layout(
        title="Contour Statistics",
        width=700,
        height=400,
        margin=dict(l=20, r=20, t=60, b=20)
    )

    return fig


def create_intensity_histogram(image: ImageArray) -> go.Figure:
    """
    Create histogram of image intensities.

    Args:
        image: Input image

    Returns:
        Plotly histogram figure
    """
    fig = go.Figure()

    fig.add_trace(
        go.Histogram(
            x=image.flatten(),
            nbinsx=50,
            name="Intensity Distribution",
            marker_color='lightblue',
            opacity=0.7,
            hovertemplate="Intensity: %{x}<br>Count: %{y}<extra></extra>"
        )
    )

    fig.update_layout(
        title="Image Intensity Histogram",
        xaxis_title="Intensity Value",
        yaxis_title="Pixel Count",
        width=700,
        height=400,
        margin=dict(l=50, r=50, t=60, b=50),
        showlegend=False
    )

    return fig


def add_measurement_tools(fig: go.Figure) -> go.Figure:
    """
    Add interactive measurement tools to a figure.

    Args:
        fig: Input figure

    Returns:
        Figure with measurement tools enabled
    """
    fig.update_layout(
        # Enable drawing tools
        dragmode='drawrect',
        newshape=dict(
            line_color='cyan',
            line_width=2,
            opacity=0.8
        ),
        # Add modebar buttons for measurements
        modebar=dict(
            add=[
                'drawline',
                'drawrect',
                'drawcircle',
                'eraseshape'
            ]
        )
    )

    return fig
