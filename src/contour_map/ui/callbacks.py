"""
Dash callback functions for interactive contour mapping.

This module handles all UI interactions and updates the visualization
in response to parameter changes and user actions.
"""

import base64
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash_bootstrap_components as dbc
from dash import Input, Output, State, callback, no_update, dcc, html
from dash.exceptions import PreventUpdate
from PIL import Image

from ..constants import ComponentIDs, CONTOUR_COLORS
from ..errors import ContourMapError
from ..io import read_grayscale
from ..pipeline import process_with_cache
from ..types import ProcessingParams
from ..viz import (
    create_empty_figure,
    create_loading_figure,
    enhance_figure_performance,
    figure_comparison,
    figure_edges,
    figure_gradient,
    figure_original,
    figure_overlay
)
from .layout import create_image_preview, create_processing_status, encode_image_for_display, parse_contour_levels


def register_callbacks(app) -> None:
    """
    Register all Dash callbacks with the application.

    Args:
        app: Dash application instance
    """

    # Add export feedback callbacks
    @app.callback(
        Output(ComponentIDs.PROCESSING_STATUS, 'children', allow_duplicate=True),
        [Input(ComponentIDs.EXPORT_PNG_BTN, 'n_clicks'),
         Input(ComponentIDs.EXPORT_SVG_BTN, 'n_clicks'),
         Input(ComponentIDs.EXPORT_JSON_BTN, 'n_clicks')],
        prevent_initial_call=True
    )
    def show_export_feedback(png_clicks, svg_clicks, json_clicks):
        """Show feedback when export buttons are clicked."""
        import dash
        ctx = dash.callback_context

        if not ctx.triggered:
            raise PreventUpdate

        button_id = ctx.triggered[0]['prop_id'].split('.')[0]

        if button_id == ComponentIDs.EXPORT_PNG_BTN:
            export_type = "PNG"
        elif button_id == ComponentIDs.EXPORT_SVG_BTN:
            export_type = "SVG"
        elif button_id == ComponentIDs.EXPORT_JSON_BTN:
            export_type = "JSON"
        else:
            raise PreventUpdate

        return [html.Div([
            html.I(className="fas fa-download text-info me-2"),
            html.Span(f"Exporting {export_type}...", className="small fw-bold text-info")
        ])]

    @app.callback(
        [Output(ComponentIDs.IMAGE_STORE, 'data'),
         Output(ComponentIDs.IMAGE_PREVIEW, 'children'),
         Output(ComponentIDs.METADATA_PANEL, 'children')],
        Input(ComponentIDs.UPLOAD_IMAGE, 'contents'),
        State(ComponentIDs.UPLOAD_IMAGE, 'filename')
    )
    def handle_image_upload(contents: Optional[str], filename: Optional[str]) -> Tuple[Optional[Dict], List[Any], List[Any]]:
        """Handle image upload and display preview."""
        if not contents:
            raise PreventUpdate

        try:
            # Decode uploaded image
            content_type, content_string = contents.split(',')
            decoded = base64.b64decode(content_string)

            # Load image with PIL
            pil_image = Image.open(io.BytesIO(decoded))

            # Convert to grayscale if needed
            if pil_image.mode != 'L':
                pil_image = pil_image.convert('L')

            # Convert to numpy array
            image_array = np.array(pil_image, dtype=np.uint8)

            # Create metadata
            metadata = {
                'width': pil_image.width,
                'height': pil_image.height,
                'format': pil_image.format or 'Unknown',
                'mode': pil_image.mode,
                'file_size_mb': len(decoded) / (1024 * 1024),
                'filename': filename or 'uploaded_image'
            }

            # Store image data
            image_data = {
                'array': image_array.tolist(),
                'shape': image_array.shape,
                'dtype': str(image_array.dtype),
                'metadata': metadata
            }

            # Create preview
            preview_components = create_image_preview(contents, metadata)

            # Create metadata display
            metadata_components = [
                html.Div([
                    html.H6("✅ Image Loaded Successfully", className="text-success fw-bold"),
                    html.P(f"Ready to process {metadata['width']}×{metadata['height']} image",
                          className="small text-muted mb-0")
                ])
            ]

            return image_data, preview_components, metadata_components

        except Exception as e:
            error_msg = f"Error loading image: {str(e)}"
            return None, [], [html.Div([
                html.H6("❌ Upload Error", className="text-danger fw-bold"),
                html.P(error_msg, className="small text-danger mb-0")
            ])]


    @app.callback(
        Output('processing-results-store', 'data'),
        [Input(ComponentIDs.SIGMA_SLIDER, 'value'),
         Input(ComponentIDs.SOBEL_KSIZE, 'value'),
         Input(ComponentIDs.CANNY_LOW, 'value'),
         Input(ComponentIDs.CONTOUR_LEVELS, 'value')],
        State(ComponentIDs.IMAGE_STORE, 'data')
    )
    def update_processing_results(sigma: float, sobel_ksize: int, canny_range: List[int],
                                levels_str: str, image_data: Optional[Dict]) -> Optional[Dict]:
        """Update processing results when parameters change."""
        if not image_data:
            raise PreventUpdate

        try:
            # Reconstruct image array
            image_array = np.array(image_data['array'], dtype=np.uint8)

            # Parse parameters
            canny_low, canny_high = canny_range if isinstance(canny_range, list) and len(canny_range) == 2 else [50, 150]
            levels = parse_contour_levels(levels_str)

            if not levels:
                levels = [50, 100, 150, 200]  # Default levels

            # Create processing parameters
            params = ProcessingParams(
                sigma=sigma,
                sobel_ksize=sobel_ksize,
                canny_low=canny_low,
                canny_high=canny_high,
                levels=levels
            )

            # Process image
            result = process_with_cache(image_array, params)

            # Convert results to serializable format
            return {
                'original': result.original.tolist(),
                'smoothed': result.smoothed.tolist(),
                'gradient_magnitude': result.gradient_magnitude.tolist(),
                'edges': result.edges.tolist(),
                'contours_by_level': {
                    str(level): [[list(point) for point in contour] for contour in contours]
                    for level, contours in result.contours_by_level.items()
                },
                'processing_time_ms': result.processing_time_ms,
                'total_contours': result.total_contours,
                'params': {
                    'sigma': params.sigma,
                    'sobel_ksize': params.sobel_ksize,
                    'canny_low': params.canny_low,
                    'canny_high': params.canny_high,
                    'levels': params.levels
                }
            }

        except Exception as e:
            # Return error state
            return {'error': str(e)}


    @app.callback(
        Output('visualization-content', 'children'),
        [Input('visualization-tabs', 'active_tab'),
         Input('processing-results-store', 'data'),
         Input(ComponentIDs.SHOW_EDGES, 'value')],
        State(ComponentIDs.IMAGE_STORE, 'data')
    )
    def update_visualization(active_tab: str, results_data: Optional[Dict],
                           display_options: List[str], image_data: Optional[Dict]) -> Any:
        """Update visualization with proper Plotly Figure objects."""
        print(f"DEBUG: update_visualization called with tab={active_tab}")

        # Handle missing data cases
        if not image_data:
            empty_fig = create_empty_figure("📁 Upload an image to get started")
            return dcc.Graph(figure=empty_fig, style={'height': '600px'})

        if not results_data:
            empty_fig = create_empty_figure("⚙️ Adjust parameters to process the image")
            return dcc.Graph(figure=empty_fig, style={'height': '600px'})

        if 'error' in results_data:
            error_fig = create_empty_figure(f"❌ Processing Error: {results_data['error']}")
            return dcc.Graph(figure=error_fig, style={'height': '600px'})

        try:
            print(f"DEBUG: Processing tab: {active_tab}")

            # Reconstruct arrays
            original = np.array(results_data['original'], dtype=np.uint8)
            gradient = np.array(results_data['gradient_magnitude'], dtype=np.float32)
            edges = np.array(results_data['edges'], dtype=np.uint8)

            # Reconstruct contours
            contours_by_level = {}
            for level_str, contours_list in results_data['contours_by_level'].items():
                level = int(level_str)
                contours_by_level[level] = [
                    [(point[0], point[1]) for point in contour]
                    for contour in contours_list
                ]

            # Parse display options
            display_options = display_options or []
            show_edges = 'edges' in display_options
            show_gradient = 'gradient' in display_options

            # Create proper Plotly figures
            if active_tab == 'original':
                print("DEBUG: Creating original figure")
                # Create simple heatmap for original image
                fig = go.Figure()
                fig.add_trace(go.Heatmap(
                    z=original,
                    colorscale='gray',
                    showscale=True,
                    colorbar=dict(title="Intensity"),
                    hovertemplate="X: %{x}<br>Y: %{y}<br>Intensity: %{z}<extra></extra>"
                ))
                fig.update_layout(
                    title="📷 Original Image",
                    xaxis_title="X (pixels)",
                    yaxis_title="Y (pixels)",
                    yaxis=dict(autorange='reversed'),
                    width=700,
                    height=600
                )

            elif active_tab == 'gradient':
                print("DEBUG: Creating gradient figure")
                # Create proper gradient heatmap
                fig = go.Figure()
                fig.add_trace(go.Heatmap(
                    z=gradient,
                    colorscale='viridis',
                    showscale=True,
                    colorbar=dict(title="Gradient Magnitude"),
                    hovertemplate="X: %{x}<br>Y: %{y}<br>Magnitude: %{z:.2f}<extra></extra>"
                ))
                fig.update_layout(
                    title="📈 Gradient Magnitude",
                    xaxis_title="X (pixels)",
                    yaxis_title="Y (pixels)",
                    yaxis=dict(autorange='reversed'),
                    width=700,
                    height=600
                )

            elif active_tab == 'edges':
                print("DEBUG: Creating edges figure")
                # Create binary edge visualization
                edge_binary = (edges > 0).astype(int)
                fig = go.Figure()
                fig.add_trace(go.Heatmap(
                    z=edge_binary,
                    colorscale=[[0, 'black'], [1, 'white']],
                    showscale=True,
                    colorbar=dict(title="Edge", tickvals=[0, 1], ticktext=["No", "Yes"]),
                    hovertemplate="X: %{x}<br>Y: %{y}<br>Edge: %{z}<extra></extra>"
                ))
                fig.update_layout(
                    title="🔍 Canny Edges",
                    xaxis_title="X (pixels)",
                    yaxis_title="Y (pixels)",
                    yaxis=dict(autorange='reversed'),
                    width=700,
                    height=600
                )

            elif active_tab == 'overlay':
                print("DEBUG: Creating overlay figure")
                # Create overlay with contours
                fig = go.Figure()

                # Base image
                fig.add_trace(go.Heatmap(
                    z=original,
                    colorscale='gray',
                    opacity=0.8,
                    showscale=False,
                    name="Original",
                    hovertemplate="X: %{x}<br>Y: %{y}<br>Intensity: %{z}<extra></extra>"
                ))

                # Add contours
                color_idx = 0
                for level in sorted(contours_by_level.keys()):
                    contours = contours_by_level[level]
                    if not contours:
                        continue

                    color = CONTOUR_COLORS[color_idx % len(CONTOUR_COLORS)]

                    for i, contour in enumerate(contours):
                        if len(contour) < 2:
                            continue

                        x_coords = [point[0] for point in contour]
                        y_coords = [point[1] for point in contour]

                        fig.add_trace(go.Scatter(
                            x=x_coords,
                            y=y_coords,
                            mode='lines',
                            line=dict(color=color, width=2),
                            name=f"Level {level}" if i == 0 else None,
                            showlegend=(i == 0),
                            hovertemplate=f"Level {level}<br>X: %{{x:.1f}}<br>Y: %{{y:.1f}}<extra></extra>"
                        ))

                    color_idx += 1

                fig.update_layout(
                    title="🎯 Contour Overlay",
                    xaxis_title="X (pixels)",
                    yaxis_title="Y (pixels)",
                    yaxis=dict(autorange='reversed'),
                    width=800,
                    height=700,
                    legend=dict(x=1.02, y=1)
                )

            elif active_tab == 'comparison':
                print("DEBUG: Creating comparison figure")
                # Create 2x2 subplot comparison
                fig = make_subplots(
                    rows=2, cols=2,
                    subplot_titles=("Original", "Gradient", "Edges", "Contours"),
                    specs=[[{"type": "xy"}, {"type": "xy"}],
                           [{"type": "xy"}, {"type": "xy"}]]
                )

                # Original (1,1)
                fig.add_trace(go.Heatmap(z=original, colorscale='gray', showscale=False), row=1, col=1)

                # Gradient (1,2)
                fig.add_trace(go.Heatmap(z=gradient, colorscale='viridis', showscale=False), row=1, col=2)

                # Edges (2,1)
                edge_binary = (edges > 0).astype(int)
                fig.add_trace(go.Heatmap(z=edge_binary, colorscale=[[0, 'black'], [1, 'white']], showscale=False), row=2, col=1)

                # Contours on original (2,2)
                fig.add_trace(go.Heatmap(z=original, colorscale='gray', showscale=False), row=2, col=2)

                # Add contours to subplot (2,2)
                color_idx = 0
                for level in sorted(contours_by_level.keys()):
                    contours = contours_by_level[level]
                    if contours:
                        color = CONTOUR_COLORS[color_idx % len(CONTOUR_COLORS)]
                        for contour in contours[:3]:  # Limit for performance
                            if len(contour) >= 2:
                                x_coords = [p[0] for p in contour]
                                y_coords = [p[1] for p in contour]
                                fig.add_trace(go.Scatter(
                                    x=x_coords, y=y_coords,
                                    mode='lines', line=dict(color=color, width=1),
                                    showlegend=False
                                ), row=2, col=2)
                        color_idx += 1

                # Update layout for all subplots
                for row in [1, 2]:
                    for col in [1, 2]:
                        fig.update_xaxes(showgrid=False, row=row, col=col)
                        fig.update_yaxes(showgrid=False, autorange='reversed', row=row, col=col)

                fig.update_layout(
                    title="📊 Processing Comparison",
                    height=800,
                    showlegend=False
                )

            else:
                print(f"DEBUG: Unknown tab: {active_tab}")
                fig = create_empty_figure("Select a visualization tab above")

            print("DEBUG: Figure created, validating...")

            # Validate figure is a proper Plotly figure
            if not isinstance(fig, go.Figure):
                print(f"DEBUG: Invalid figure type: {type(fig)}")
                fig = create_empty_figure("Invalid figure generated")

            print("DEBUG: Returning dcc.Graph with figure")

            # Return dcc.Graph with the figure
            return dcc.Graph(
                figure=fig,
                style={'height': '700px'},
                config={
                    'displayModeBar': True,
                    'displaylogo': False
                }
            )

        except Exception as e:
            import traceback
            error_details = traceback.format_exc()
            print(f"DEBUG: Exception in visualization: {error_details}")
            error_fig = create_empty_figure(f"🔧 Error: {str(e)}")
            return dcc.Graph(figure=error_fig, style={'height': '600px'})


    @app.callback(
        Output(ComponentIDs.PROCESSING_STATUS, 'children'),
        Input('processing-results-store', 'data')
    )
    def update_processing_status(results_data: Optional[Dict]) -> List[Any]:
        """Update processing status display."""
        if not results_data:
            return []

        if 'error' in results_data:
            return [
                html.Div([
                    html.I(className="fas fa-exclamation-triangle text-warning me-2"),
                    html.Span(f"Error: {results_data['error']}", className="small")
                ])
            ]

        # Show success status
        processing_time = results_data.get('processing_time_ms', 0)
        total_contours = results_data.get('total_contours', 0)

        return [
            html.Div([
                html.I(className="fas fa-check-circle text-success me-2"),
                html.Span(f"Processed in {processing_time:.1f}ms", className="small fw-bold"),
                html.Br(),
                html.Span(f"Found {total_contours} contours", className="small text-muted")
            ])
        ]


    @app.callback(
        Output(ComponentIDs.CONTOUR_LEVELS, 'value'),
        Input('reset-levels-btn', 'n_clicks'),
        prevent_initial_call=True
    )
    def reset_contour_levels(n_clicks: Optional[int]) -> str:
        """Reset contour levels to default."""
        if n_clicks:
            return "50, 100, 150, 200"
        raise PreventUpdate


    @app.callback(
        Output(ComponentIDs.DOWNLOAD_PNG, 'data'),
        Input(ComponentIDs.EXPORT_PNG_BTN, 'n_clicks'),
        [State('processing-results-store', 'data'),
         State(ComponentIDs.IMAGE_STORE, 'data'),
         State('visualization-tabs', 'active_tab'),
         State(ComponentIDs.SHOW_EDGES, 'value')],
        prevent_initial_call=True
    )
    def export_png(n_clicks: Optional[int], results_data: Optional[Dict],
                  image_data: Optional[Dict], active_tab: str,
                  display_options: List[str]) -> Optional[Dict]:
        """Export current visualization as PNG."""
        if not n_clicks or not results_data or not image_data:
            raise PreventUpdate

        try:
            # Reconstruct arrays
            original = np.array(results_data['original'], dtype=np.uint8)
            gradient = np.array(results_data['gradient_magnitude'], dtype=np.float32)
            edges = np.array(results_data['edges'], dtype=np.uint8)

            # Reconstruct contours
            contours_by_level = {}
            for level_str, contours_list in results_data['contours_by_level'].items():
                level = int(level_str)
                contours_by_level[level] = [
                    [(point[0], point[1]) for point in contour]
                    for contour in contours_list
                ]

            # Generate the appropriate image based on active tab
            if active_tab == 'gradient':
                export_image = (gradient / gradient.max() * 255).astype(np.uint8)
            elif active_tab == 'edges':
                export_image = edges
            else:
                # For original and overlay, export the original image
                export_image = original

            # Convert to PIL and save to bytes
            pil_image = Image.fromarray(export_image, mode='L')
            buffer = io.BytesIO()
            pil_image.save(buffer, format='PNG')

            # Clean filename from metadata
            base_filename = image_data['metadata']['filename']
            if '.' in base_filename:
                base_filename = base_filename.rsplit('.', 1)[0]

            filename = f"{base_filename}_{active_tab}_contours.png"

            return {
                'content': base64.b64encode(buffer.getvalue()).decode(),
                'filename': filename,
                'type': 'image/png',
                'base64': True
            }

        except Exception as e:
            print(f"PNG export error: {e}")  # Debug logging
            raise PreventUpdate


    @app.callback(
        Output(ComponentIDs.DOWNLOAD_SVG, 'data'),
        Input(ComponentIDs.EXPORT_SVG_BTN, 'n_clicks'),
        [State('processing-results-store', 'data'),
         State(ComponentIDs.IMAGE_STORE, 'data')],
        prevent_initial_call=True
    )
    def export_svg(n_clicks: Optional[int], results_data: Optional[Dict],
                  image_data: Optional[Dict]) -> Optional[Dict]:
        """Export contours as SVG."""
        if not n_clicks or not results_data or not image_data:
            raise PreventUpdate

        try:
            from ..io import contours_to_svg
            import tempfile
            import os

            # Reconstruct contours
            contours_by_level = {}
            for level_str, contours_list in results_data['contours_by_level'].items():
                level = int(level_str)
                contours_by_level[level] = [
                    [(point[0], point[1]) for point in contour]
                    for contour in contours_list
                ]

            # Create temporary SVG file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.svg', delete=False) as tmp_file:
                tmp_path = Path(tmp_file.name)

            # Generate SVG
            contours_to_svg(
                contours_by_level,
                image_data['metadata']['width'],
                image_data['metadata']['height'],
                tmp_path
            )

            # Read SVG content
            with open(tmp_path, 'r', encoding='utf-8') as f:
                svg_content = f.read()

            # Clean up temporary file
            try:
                os.unlink(tmp_path)
            except:
                pass

            # Clean filename from metadata
            base_filename = image_data['metadata']['filename']
            if '.' in base_filename:
                base_filename = base_filename.rsplit('.', 1)[0]

            filename = f"{base_filename}_contours.svg"

            return {
                'content': svg_content,
                'filename': filename,
                'type': 'image/svg+xml'
            }

        except Exception as e:
            print(f"SVG export error: {e}")  # Debug logging
            raise PreventUpdate


    @app.callback(
        Output(ComponentIDs.DOWNLOAD_JSON, 'data'),
        Input(ComponentIDs.EXPORT_JSON_BTN, 'n_clicks'),
        [State('processing-results-store', 'data'),
         State(ComponentIDs.IMAGE_STORE, 'data')],
        prevent_initial_call=True
    )
    def export_json(n_clicks: Optional[int], results_data: Optional[Dict],
                   image_data: Optional[Dict]) -> Optional[Dict]:
        """Export contours and metadata as JSON."""
        if not n_clicks or not results_data or not image_data:
            raise PreventUpdate

        try:
            from datetime import datetime

            # Create comprehensive export data
            export_data = {
                'schema_version': '1.0',
                'export_timestamp': datetime.utcnow().isoformat() + 'Z',
                'image_info': image_data['metadata'],
                'processing_params': results_data['params'],
                'contours': [],
                'statistics': {
                    'total_contours': results_data['total_contours'],
                    'processing_time_ms': results_data['processing_time_ms']
                }
            }

            # Add contours with proper structure
            for level_str, contours_list in results_data['contours_by_level'].items():
                level = int(level_str)
                for i, contour in enumerate(contours_list):
                    contour_obj = {
                        'level': level,
                        'contour_id': i,
                        'num_points': len(contour),
                        'points': [{'x': round(point[0], 2), 'y': round(point[1], 2)} for point in contour]
                    }

                    # Add basic contour properties
                    if len(contour) >= 3:
                        # Calculate area using shoelace formula
                        area = 0.0
                        n = len(contour)
                        for j in range(n):
                            k = (j + 1) % n
                            area += contour[j][0] * contour[k][1]
                            area -= contour[k][0] * contour[j][1]
                        contour_obj['area'] = abs(area) / 2.0

                        # Calculate perimeter
                        perimeter = 0.0
                        for j in range(n):
                            k = (j + 1) % n
                            dx = contour[k][0] - contour[j][0]
                            dy = contour[k][1] - contour[j][1]
                            perimeter += (dx*dx + dy*dy)**0.5
                        contour_obj['perimeter'] = perimeter

                        # Check if closed
                        first_x, first_y = contour[0]
                        last_x, last_y = contour[-1]
                        distance = ((last_x - first_x)**2 + (last_y - first_y)**2)**0.5
                        contour_obj['is_closed'] = distance <= 2.0

                    export_data['contours'].append(contour_obj)

            json_content = json.dumps(export_data, indent=2, ensure_ascii=False)

            # Clean filename from metadata
            base_filename = image_data['metadata']['filename']
            if '.' in base_filename:
                base_filename = base_filename.rsplit('.', 1)[0]

            filename = f"{base_filename}_contours.json"

            return {
                'content': json_content,
                'filename': filename,
                'type': 'application/json'
            }

        except Exception as e:
            print(f"JSON export error: {e}")  # Debug logging
            raise PreventUpdate


    @app.callback(
        Output('visualization-stats', 'children'),
        [Input('visualization-tabs', 'active_tab'),
         Input('processing-results-store', 'data')],
        State(ComponentIDs.IMAGE_STORE, 'data')
    )
    def update_visualization_stats(active_tab: str, results_data: Optional[Dict],
                                 image_data: Optional[Dict]) -> List[Any]:
        """Update statistics panel based on active tab and results."""
        if not results_data or not image_data or 'error' in results_data:
            return []

        try:
            stats_components = []

            # Common statistics
            processing_time = results_data.get('processing_time_ms', 0)
            total_contours = results_data.get('total_contours', 0)
            image_shape = image_data.get('shape', [0, 0])

            if active_tab == 'original':
                # Show image statistics
                metadata = image_data.get('metadata', {})
                stats_components.append(
                    html.Div([
                        html.Small([
                            html.Strong("Image: "),
                            f"{metadata.get('width', '?')}×{metadata.get('height', '?')} pixels | ",
                            f"{metadata.get('file_size_mb', 0):.1f} MB | ",
                            f"Format: {metadata.get('format', 'Unknown')}"
                        ], className="text-muted")
                    ])
                )

            elif active_tab == 'gradient':
                # Show gradient statistics
                gradient = np.array(results_data['gradient_magnitude'], dtype=np.float32)
                stats_components.append(
                    html.Div([
                        html.Small([
                            html.Strong("Gradient: "),
                            f"Max magnitude: {gradient.max():.2f} | ",
                            f"Mean: {gradient.mean():.2f} | ",
                            f"Std: {gradient.std():.2f}"
                        ], className="text-muted")
                    ])
                )

            elif active_tab == 'edges':
                # Show edge statistics
                edges = np.array(results_data['edges'], dtype=np.uint8)
                edge_pixels = np.sum(edges > 0)
                total_pixels = edges.size
                edge_density = (edge_pixels / total_pixels * 100) if total_pixels > 0 else 0

                stats_components.append(
                    html.Div([
                        html.Small([
                            html.Strong("Edges: "),
                            f"{edge_pixels:,} edge pixels | ",
                            f"Density: {edge_density:.2f}% | ",
                            f"Canny thresholds: {results_data['params']['canny_low']}-{results_data['params']['canny_high']}"
                        ], className="text-muted")
                    ])
                )

            elif active_tab == 'overlay':
                # Show contour statistics
                contour_counts = {}
                for level_str, contours_list in results_data['contours_by_level'].items():
                    level = int(level_str)
                    contour_counts[level] = len(contours_list)

                counts_text = " | ".join([f"L{level}: {count}" for level, count in sorted(contour_counts.items())])

                stats_components.append(
                    html.Div([
                        html.Small([
                            html.Strong("Contours: "),
                            f"Total: {total_contours} | ",
                            counts_text
                        ], className="text-muted")
                    ])
                )

            elif active_tab == 'comparison':
                # Show overall processing statistics
                params = results_data.get('params', {})
                stats_components.append(
                    html.Div([
                        html.Small([
                            html.Strong("Processing: "),
                            f"σ={params.get('sigma', 0):.1f} | ",
                            f"Sobel={params.get('sobel_ksize', 3)} | ",
                            f"Canny={params.get('canny_low', 50)}-{params.get('canny_high', 150)} | ",
                            f"Time: {processing_time:.1f}ms"
                        ], className="text-muted")
                    ])
                )

            return stats_components

        except Exception as e:
            return [html.Small(f"Stats error: {e}", className="text-danger")]


    @app.callback(
        Output('processing-results-store', 'data', allow_duplicate=True),
        Input('refresh-viz-btn', 'n_clicks'),
        [State(ComponentIDs.IMAGE_STORE, 'data'),
         State(ComponentIDs.SIGMA_SLIDER, 'value'),
         State(ComponentIDs.SOBEL_KSIZE, 'value'),
         State(ComponentIDs.CANNY_LOW, 'value'),
         State(ComponentIDs.CONTOUR_LEVELS, 'value')],
        prevent_initial_call=True
    )
    def refresh_processing(n_clicks: Optional[int], image_data: Optional[Dict],
                         sigma: float, sobel_ksize: int, canny_range: List[int],
                         levels_str: str) -> Optional[Dict]:
        """Force refresh of processing results (bypass cache)."""
        if not n_clicks or not image_data:
            raise PreventUpdate

        try:
            # Force recomputation by clearing cache for this image
            from ..pipeline.caching import get_global_cache
            cache = get_global_cache()

            # Reconstruct image array
            image_array = np.array(image_data['array'], dtype=np.uint8)

            # Parse parameters
            canny_low, canny_high = canny_range if isinstance(canny_range, list) and len(canny_range) == 2 else [50, 150]
            levels = parse_contour_levels(levels_str)

            if not levels:
                levels = [50, 100, 150, 200]

            # Create processing parameters
            params = ProcessingParams(
                sigma=sigma,
                sobel_ksize=sobel_ksize,
                canny_low=canny_low,
                canny_high=canny_high,
                levels=levels
            )

            # Process with forced recomputation
            result = process_with_cache(image_array, params, cache_manager=cache, force_recompute=True)

            # Convert results to serializable format
            return {
                'original': result.original.tolist(),
                'smoothed': result.smoothed.tolist(),
                'gradient_magnitude': result.gradient_magnitude.tolist(),
                'edges': result.edges.tolist(),
                'contours_by_level': {
                    str(level): [[list(point) for point in contour] for contour in contours]
                    for level, contours in result.contours_by_level.items()
                },
                'processing_time_ms': result.processing_time_ms,
                'total_contours': result.total_contours,
                'params': {
                    'sigma': params.sigma,
                    'sobel_ksize': params.sobel_ksize,
                    'canny_low': params.canny_low,
                    'canny_high': params.canny_high,
                    'levels': params.levels
                }
            }

        except Exception as e:
            return {'error': f"Refresh failed: {str(e)}"}
