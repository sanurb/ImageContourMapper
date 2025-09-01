"""
SVG export functionality for contours.

This module provides vectorized export of contours as SVG paths
with proper coordinate system handling and styling options.
"""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from ..errors import SVGExportError
from ..types import Contours


def contours_to_svg(
    contours_by_level: dict[int, Contours],
    image_width: int,
    image_height: int,
    output_path: Path,
    include_image_background: bool = False,
    image_path: Path | None = None,
    stroke_width: float = 1.0,
    colors: list[str] | None = None
) -> None:
    """
    Export contours as SVG vector graphics.

    Args:
        contours_by_level: Dictionary mapping levels to contour lists
        image_width: Original image width
        image_height: Original image height
        output_path: Path for SVG output
        include_image_background: Whether to include original image as background
        image_path: Path to original image (if including background)
        stroke_width: Width of contour strokes
        colors: List of colors for different levels (hex format)

    Raises:
        SVGExportError: If export fails
    """
    from ..constants import CONTOUR_COLORS

    try:
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Use default colors if none provided
        if colors is None:
            colors = CONTOUR_COLORS

        # Create SVG root element
        svg = ET.Element("svg")
        svg.set("xmlns", "http://www.w3.org/2000/svg")
        svg.set("width", str(image_width))
        svg.set("height", str(image_height))
        svg.set("viewBox", f"0 0 {image_width} {image_height}")

        # Add title and description
        title = ET.SubElement(svg, "title")
        title.text = "Contour Map"

        desc = ET.SubElement(svg, "desc")
        desc.text = f"Contours extracted from image ({image_width}x{image_height})"

        # Add background image if requested
        if include_image_background and image_path and image_path.exists():
            _add_image_background(svg, image_path, image_width, image_height)

        # Add contours for each level
        level_idx = 0
        for level in sorted(contours_by_level.keys()):
            contours = contours_by_level[level]
            if not contours:
                continue

            # Create group for this level
            group = ET.SubElement(svg, "g")
            group.set("id", f"level-{level}")
            group.set("data-level", str(level))

            # Choose color for this level
            color = colors[level_idx % len(colors)]

            # Add each contour as a path
            for contour_idx, contour in enumerate(contours):
                if len(contour) < 2:
                    continue

                path_element = ET.SubElement(group, "path")
                path_element.set("id", f"level-{level}-contour-{contour_idx}")
                path_element.set("d", _contour_to_path_data(contour))
                path_element.set("fill", "none")
                path_element.set("stroke", color)
                path_element.set("stroke-width", str(stroke_width))
                path_element.set("stroke-linecap", "round")
                path_element.set("stroke-linejoin", "round")
                path_element.set("data-level", str(level))
                path_element.set("data-contour", str(contour_idx))

            level_idx += 1

        # Add CSS styles
        _add_svg_styles(svg, colors, stroke_width)

        # Write SVG file
        tree = ET.ElementTree(svg)
        ET.indent(tree, space="  ", level=0)  # Pretty formatting
        tree.write(output_path, encoding="utf-8", xml_declaration=True)

    except Exception as e:
        raise SVGExportError(str(output_path), f"Failed to export SVG: {e}") from e


def _contour_to_path_data(contour: list[tuple[float, float]]) -> str:
    """
    Convert contour points to SVG path data string.

    Args:
        contour: List of (x, y) coordinate tuples

    Returns:
        SVG path data string
    """
    if not contour:
        return ""

    # Start with Move command
    path_data = [f"M {contour[0][0]:.2f} {contour[0][1]:.2f}"]

    # Add Line commands for remaining points
    for x, y in contour[1:]:
        path_data.append(f"L {x:.2f} {y:.2f}")

    # Close path if it's a closed contour (first and last points are close)
    if len(contour) > 2:
        first_x, first_y = contour[0]
        last_x, last_y = contour[-1]
        distance = ((last_x - first_x)**2 + (last_y - first_y)**2)**0.5

        if distance < 2.0:  # Close if endpoints are within 2 pixels
            path_data.append("Z")

    return " ".join(path_data)


def _add_image_background(svg: ET.Element, image_path: Path, width: int, height: int) -> None:
    """
    Add original image as background to SVG.

    Args:
        svg: SVG root element
        image_path: Path to original image
        width: Image width
        height: Image height
    """
    import base64

    try:
        # Read and encode image as base64
        with open(image_path, "rb") as img_file:
            img_data = img_file.read()

        # Determine MIME type from file extension
        ext = image_path.suffix.lower()
        if ext in ('.jpg', '.jpeg'):
            mime_type = 'image/jpeg'
        elif ext == '.png':
            mime_type = 'image/png'
        elif ext in ('.bmp'):
            mime_type = 'image/bmp'
        else:
            mime_type = 'image/png'  # Default

        # Encode as data URL
        b64_data = base64.b64encode(img_data).decode('utf-8')
        data_url = f"data:{mime_type};base64,{b64_data}"

        # Add image element
        image_elem = ET.SubElement(svg, "image")
        image_elem.set("x", "0")
        image_elem.set("y", "0")
        image_elem.set("width", str(width))
        image_elem.set("height", str(height))
        image_elem.set("href", data_url)
        image_elem.set("opacity", "0.7")  # Make it semi-transparent

    except Exception:
        # If we can't include the image, just skip it
        pass


def _add_svg_styles(svg: ET.Element, colors: list[str], stroke_width: float) -> None:
    """
    Add CSS styles to SVG.

    Args:
        svg: SVG root element
        colors: List of colors
        stroke_width: Stroke width
    """
    style = ET.SubElement(svg, "style")
    style.set("type", "text/css")

    css_rules = [
        "/* Contour map styles */",
        f"path {{ stroke-width: {stroke_width}px; }}",
        "path:hover { stroke-width: " + str(stroke_width * 2) + "px; opacity: 0.8; }",
        ".contour-group:hover { opacity: 0.9; }",
    ]

    # Add level-specific styles
    for i, color in enumerate(colors):
        css_rules.append(f"g[data-level] path:nth-child({i+1}) {{ stroke: {color}; }}")

    style.text = "\n".join(css_rules)


def export_contours_with_metadata(
    contours_by_level: dict[int, Contours],
    metadata: dict[str, Any],
    output_path: Path,
    **kwargs: Any
) -> None:
    """
    Export contours to SVG with embedded metadata.

    Args:
        contours_by_level: Dictionary mapping levels to contour lists
        metadata: Processing metadata to embed
        output_path: Path for SVG output
        **kwargs: Additional arguments for contours_to_svg

    Raises:
        SVGExportError: If export fails
    """
    try:
        # Extract image dimensions from metadata
        image_width = metadata.get("image_width", metadata.get("width", 100))
        image_height = metadata.get("image_height", metadata.get("height", 100))

        # Call main export function
        contours_to_svg(
            contours_by_level,
            image_width,
            image_height,
            output_path,
            **kwargs
        )

        # Add metadata to the SVG file
        _embed_metadata_in_svg(output_path, metadata)

    except Exception as e:
        raise SVGExportError(str(output_path), f"Failed to export with metadata: {e}") from e


def _embed_metadata_in_svg(svg_path: Path, metadata: dict[str, Any]) -> None:
    """
    Embed metadata in SVG file as custom elements.

    Args:
        svg_path: Path to SVG file
        metadata: Metadata to embed
    """
    try:
        # Parse existing SVG
        tree = ET.parse(svg_path)
        root = tree.getroot()

        # Add metadata group
        metadata_group = ET.SubElement(root, "g")
        metadata_group.set("id", "metadata")
        metadata_group.set("style", "display: none;")

        # Add metadata as custom elements
        for key, value in metadata.items():
            meta_elem = ET.SubElement(metadata_group, "metadata")
            meta_elem.set("name", str(key))
            meta_elem.set("value", str(value))

        # Write back to file
        ET.indent(tree, space="  ", level=0)
        tree.write(svg_path, encoding="utf-8", xml_declaration=True)

    except Exception:
        # If metadata embedding fails, don't fail the entire export
        pass


def validate_svg_output(svg_path: Path) -> dict[str, Any]:
    """
    Validate SVG output and return basic statistics.

    Args:
        svg_path: Path to SVG file

    Returns:
        Dictionary with SVG statistics

    Raises:
        SVGExportError: If validation fails
    """
    try:
        if not svg_path.exists():
            raise SVGExportError(str(svg_path), "SVG file does not exist")

        # Parse SVG
        tree = ET.parse(svg_path)
        root = tree.getroot()

        # Count elements
        paths = root.findall(".//path")
        groups = root.findall(".//g")

        # Get dimensions
        width = root.get("width", "unknown")
        height = root.get("height", "unknown")
        viewbox = root.get("viewBox", "unknown")

        # Get file size
        file_size = svg_path.stat().st_size

        return {
            "file_size_bytes": file_size,
            "num_paths": len(paths),
            "num_groups": len(groups),
            "width": width,
            "height": height,
            "viewbox": viewbox,
            "is_valid": True,
        }

    except Exception as e:
        raise SVGExportError(str(svg_path), f"SVG validation failed: {e}") from e
