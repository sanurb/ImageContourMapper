"""
JSON export functionality for contours.

This module provides structured JSON export of contour data with
comprehensive metadata and schema validation.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from ..errors import JSONExportError
from ..types import Contours, JsonExport


def contours_to_json(
    contours_by_level: dict[int, Contours],
    metadata: dict[str, Any],
    output_path: Path,
    include_processing_params: bool = True,
    include_statistics: bool = True,
    precision: int = 2
) -> None:
    """
    Export contours and metadata to structured JSON.

    Args:
        contours_by_level: Dictionary mapping levels to contour lists
        metadata: Processing metadata
        output_path: Path for JSON output
        include_processing_params: Whether to include processing parameters
        include_statistics: Whether to include contour statistics
        precision: Number of decimal places for coordinates

    Raises:
        JSONExportError: If export fails
    """
    try:
        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Build JSON structure
        json_data = _build_json_structure(
            contours_by_level,
            metadata,
            include_processing_params,
            include_statistics,
            precision
        )

        # Write JSON file
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)

    except Exception as e:
        raise JSONExportError(str(output_path), f"Failed to export JSON: {e}") from e


def _build_json_structure(
    contours_by_level: dict[int, Contours],
    metadata: dict[str, Any],
    include_processing_params: bool,
    include_statistics: bool,
    precision: int
) -> JsonExport:
    """
    Build the complete JSON data structure.

    Args:
        contours_by_level: Dictionary mapping levels to contour lists
        metadata: Processing metadata
        include_processing_params: Whether to include processing parameters
        include_statistics: Whether to include statistics
        precision: Coordinate precision

    Returns:
        Complete JSON export structure
    """
    from ..constants import JSON_SCHEMA_VERSION
    from ..core.contours import contour_statistics

    # Base structure
    json_data: JsonExport = {
        "schema_version": JSON_SCHEMA_VERSION,
        "export_timestamp": datetime.utcnow().isoformat() + "Z",
        "image_info": _extract_image_info(metadata),
        "contours": _format_contours(contours_by_level, precision),
    }

    # Add processing parameters if requested
    if include_processing_params:
        json_data["processing_params"] = _extract_processing_params(metadata)

    # Add statistics if requested
    if include_statistics:
        json_data["statistics"] = contour_statistics(contours_by_level)

    # Add additional metadata
    json_data["metadata"] = _clean_metadata(metadata)

    return json_data


def _extract_image_info(metadata: dict[str, Any]) -> dict[str, Any]:
    """
    Extract image information from metadata.

    Args:
        metadata: Processing metadata

    Returns:
        Image information dictionary
    """
    return {
        "width": metadata.get("image_width", metadata.get("width")),
        "height": metadata.get("image_height", metadata.get("height")),
        "dtype": metadata.get("dtype"),
        "size_mb": metadata.get("size_mb"),
        "min_intensity": metadata.get("min_intensity"),
        "max_intensity": metadata.get("max_intensity"),
        "mean_intensity": metadata.get("mean_intensity"),
        "std_intensity": metadata.get("std_intensity"),
    }


def _extract_processing_params(metadata: dict[str, Any]) -> dict[str, Any]:
    """
    Extract processing parameters from metadata.

    Args:
        metadata: Processing metadata

    Returns:
        Processing parameters dictionary
    """
    params = {}

    # Extract known processing parameters
    param_keys = [
        "sigma", "sobel_ksize", "canny_low", "canny_high",
        "levels", "downsample_for_preview"
    ]

    for key in param_keys:
        if key in metadata:
            params[key] = metadata[key]

    # Add processing time if available
    if "processing_time_ms" in metadata:
        params["processing_time_ms"] = metadata["processing_time_ms"]

    return params


def _format_contours(
    contours_by_level: dict[int, Contours],
    precision: int
) -> list[dict[str, Any]]:
    """
    Format contours for JSON export.

    Args:
        contours_by_level: Dictionary mapping levels to contour lists
        precision: Coordinate precision

    Returns:
        List of formatted contour objects
    """
    formatted_contours = []

    for level in sorted(contours_by_level.keys()):
        contours = contours_by_level[level]

        for contour_idx, contour in enumerate(contours):
            # Format coordinate points
            points = [
                {
                    "x": round(x, precision),
                    "y": round(y, precision)
                }
                for x, y in contour
            ]

            # Calculate basic properties
            contour_obj = {
                "level": level,
                "contour_id": contour_idx,
                "num_points": len(points),
                "points": points,
            }

            # Add contour properties
            if len(contour) >= 3:
                contour_obj["area"] = _calculate_contour_area(contour)
                contour_obj["perimeter"] = _calculate_contour_perimeter(contour)
                contour_obj["is_closed"] = _is_contour_closed(contour)

            formatted_contours.append(contour_obj)

    return formatted_contours


def _calculate_contour_area(contour: list[tuple[float, float]]) -> float:
    """Calculate contour area using shoelace formula."""
    if len(contour) < 3:
        return 0.0

    area = 0.0
    n = len(contour)

    for i in range(n):
        j = (i + 1) % n
        area += contour[i][0] * contour[j][1]
        area -= contour[j][0] * contour[i][1]

    return abs(area) / 2.0


def _calculate_contour_perimeter(contour: list[tuple[float, float]]) -> float:
    """Calculate contour perimeter."""
    if len(contour) < 2:
        return 0.0

    perimeter = 0.0
    n = len(contour)

    for i in range(n):
        j = (i + 1) % n
        dx = contour[j][0] - contour[i][0]
        dy = contour[j][1] - contour[i][1]
        perimeter += (dx*dx + dy*dy)**0.5

    return perimeter


def _is_contour_closed(contour: list[tuple[float, float]], tolerance: float = 2.0) -> bool:
    """Check if contour is closed (first and last points are close)."""
    if len(contour) < 3:
        return False

    first_x, first_y = contour[0]
    last_x, last_y = contour[-1]
    distance = ((last_x - first_x)**2 + (last_y - first_y)**2)**0.5

    return distance <= tolerance


def _clean_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """
    Clean and filter metadata for JSON export.

    Args:
        metadata: Raw metadata dictionary

    Returns:
        Cleaned metadata dictionary
    """
    # Keys to exclude from metadata (already included elsewhere)
    exclude_keys = {
        "image_width", "image_height", "width", "height",
        "sigma", "sobel_ksize", "canny_low", "canny_high", "levels",
        "processing_time_ms", "dtype", "size_mb",
        "min_intensity", "max_intensity", "mean_intensity", "std_intensity"
    }

    cleaned = {}
    for key, value in metadata.items():
        if key not in exclude_keys:
            # Only include JSON-serializable values
            if _is_json_serializable(value):
                cleaned[key] = value

    return cleaned


def _is_json_serializable(value: Any) -> bool:
    """
    Check if a value is JSON serializable.

    Args:
        value: Value to check

    Returns:
        True if serializable, False otherwise
    """
    try:
        json.dumps(value)
        return True
    except (TypeError, ValueError):
        return False


def load_contours_from_json(json_path: Path) -> tuple[dict[int, Contours], dict[str, Any]]:
    """
    Load contours and metadata from JSON file.

    Args:
        json_path: Path to JSON file

    Returns:
        Tuple of (contours_by_level, metadata)

    Raises:
        JSONExportError: If loading fails
    """
    try:
        if not json_path.exists():
            raise JSONExportError(str(json_path), "JSON file does not exist")

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Validate schema version
        from ..constants import JSON_SCHEMA_VERSION
        schema_version = data.get("schema_version")
        if schema_version != JSON_SCHEMA_VERSION:
            raise JSONExportError(
                str(json_path),
                f"Unsupported schema version: {schema_version}"
            )

        # Extract contours
        contours_by_level = {}
        for contour_data in data.get("contours", []):
            level = contour_data["level"]
            points = [(point["x"], point["y"]) for point in contour_data["points"]]

            if level not in contours_by_level:
                contours_by_level[level] = []
            contours_by_level[level].append(points)

        # Extract metadata
        metadata = {
            "schema_version": schema_version,
            "export_timestamp": data.get("export_timestamp"),
            "image_info": data.get("image_info", {}),
            "processing_params": data.get("processing_params", {}),
            "statistics": data.get("statistics", {}),
            "metadata": data.get("metadata", {}),
        }

        return contours_by_level, metadata

    except Exception as e:
        raise JSONExportError(str(json_path), f"Failed to load JSON: {e}") from e


def validate_json_schema(json_data: dict[str, Any]) -> list[str]:
    """
    Validate JSON export schema and return any validation errors.

    Args:
        json_data: JSON data to validate

    Returns:
        List of validation error messages (empty if valid)
    """
    errors = []

    # Check required top-level fields
    required_fields = ["schema_version", "export_timestamp", "contours"]
    for field in required_fields:
        if field not in json_data:
            errors.append(f"Missing required field: {field}")

    # Validate schema version
    if "schema_version" in json_data:
        from ..constants import JSON_SCHEMA_VERSION
        if json_data["schema_version"] != JSON_SCHEMA_VERSION:
            errors.append(f"Invalid schema version: {json_data['schema_version']}")

    # Validate contours structure
    if "contours" in json_data:
        if not isinstance(json_data["contours"], list):
            errors.append("'contours' must be a list")
        else:
            for i, contour in enumerate(json_data["contours"]):
                contour_errors = _validate_contour_object(contour, i)
                errors.extend(contour_errors)

    return errors


def _validate_contour_object(contour: Any, index: int) -> list[str]:
    """
    Validate a single contour object.

    Args:
        contour: Contour object to validate
        index: Index of contour in list (for error messages)

    Returns:
        List of validation error messages
    """
    errors = []
    prefix = f"Contour {index}:"

    if not isinstance(contour, dict):
        errors.append(f"{prefix} must be an object")
        return errors

    # Check required fields
    required_fields = ["level", "points"]
    for field in required_fields:
        if field not in contour:
            errors.append(f"{prefix} missing required field '{field}'")

    # Validate level
    if "level" in contour:
        if not isinstance(contour["level"], int):
            errors.append(f"{prefix} 'level' must be an integer")
        elif not (0 <= contour["level"] <= 255):
            errors.append(f"{prefix} 'level' must be between 0 and 255")

    # Validate points
    if "points" in contour:
        if not isinstance(contour["points"], list):
            errors.append(f"{prefix} 'points' must be a list")
        else:
            for j, point in enumerate(contour["points"]):
                if not isinstance(point, dict):
                    errors.append(f"{prefix} point {j} must be an object")
                    continue

                if "x" not in point or "y" not in point:
                    errors.append(f"{prefix} point {j} must have 'x' and 'y' fields")
                    continue

                if not isinstance(point["x"], (int, float)):
                    errors.append(f"{prefix} point {j} 'x' must be a number")

                if not isinstance(point["y"], (int, float)):
                    errors.append(f"{prefix} point {j} 'y' must be a number")

    return errors
