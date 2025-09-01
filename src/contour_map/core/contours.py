"""
Contour extraction using level sets (isocontours).

This module provides robust contour extraction using matplotlib's contouring
algorithms with proper coordinate handling and filtering.
"""

from __future__ import annotations

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# Force matplotlib to use a non-interactive backend to prevent GUI issues
# This is critical for web applications and threading
try:
    matplotlib.use('Agg')  # Anti-Grain Geometry backend (no GUI)
except Exception:
    # Fallback to any available non-interactive backend
    import matplotlib.pyplot as plt
    plt.switch_backend('Agg')

from ..errors import ContourExtractionError, EmptyContourError, InvalidImageError
from ..types import Contour, Contours, ImageArray


def extract_isocontours(image: ImageArray, levels: list[int]) -> dict[int, Contours]:
    """
    Extract isocontours (level sets) from an image at specified intensity levels.

    Args:
        image: Input grayscale image (H, W) as uint8 or float32
        levels: List of intensity levels for contour extraction (0-255)

    Returns:
        Dictionary mapping level -> list of contours
        Each contour is a list of (x, y) coordinate tuples (image coord: origin top-left)

    Raises:
        InvalidImageError: If image is invalid
        ContourExtractionError: If contour extraction fails
        EmptyContourError: If no contours are found
        ValueError: If levels are invalid
    """
    from ..constants import MAX_INTENSITY_LEVEL, MIN_CONTOUR_AREA, MIN_INTENSITY_LEVEL

    # ---------- Validate levels ----------
    if not levels:
        raise ValueError("levels cannot be empty")

    for level in levels:
        if not isinstance(level, int):
            raise ValueError(f"All levels must be integers, got {type(level)} for {level}")
        if not (MIN_INTENSITY_LEVEL <= level <= MAX_INTENSITY_LEVEL):
            raise ValueError(
                f"All levels must be between {MIN_INTENSITY_LEVEL} and {MAX_INTENSITY_LEVEL}"
            )

    # ---------- Validate input image ----------
    if image.size == 0:
        raise InvalidImageError("Cannot extract contours from empty image")

    if image.ndim not in (2, 3):
        raise InvalidImageError(f"Expected 2D or 3D image, got {image.ndim}D")

    # Handle grayscale conversion if needed
    if image.ndim == 3:
        if image.shape[2] == 1:
            image = image.squeeze(axis=2)
        else:
            raise InvalidImageError("Expected grayscale image, got multi-channel")

    try:
        # Convert to float for contour extraction (matplotlib expects floats)
        work_image = image.astype(np.float64, copy=False)

        height, width = work_image.shape

        # Create a dedicated figure/axes; avoid relying on implicit state.
        fig, ax = plt.subplots()

        # Use array-index coordinates (x=j, y=i) in matplotlib's data space (origin bottom-left).
        # We intentionally do NOT pass explicit X/Y grids here.
        # Matplotlib returns a QuadContourSet with 'allsegs' holding vertices per level.
        cs = ax.contour(work_image, levels=levels)

        # Collect contours by level using the stable 'allsegs' attribute instead of 'collections'.
        # 'allsegs' is a list with length == number of levels; each entry is a list of (N_i, 2) arrays.
        if not hasattr(cs, "allsegs"):
            # Defensive: older/newer mpl should have 'allsegs'; if not, fall back error.
            raise AttributeError("Matplotlib QuadContourSet missing 'allsegs' attribute")

        all_segments = cs.allsegs  # list[list[np.ndarray]]

        contours_by_level: dict[int, Contours] = {}

        for level_idx, level in enumerate(cs.levels):
            level_contours: Contours = []
            if level_idx < len(all_segments):
                segments_for_level = all_segments[level_idx]  # list[np.ndarray], each (N, 2)
                for seg in segments_for_level:
                    # seg columns: [x, y] in matplotlib coords (origin at bottom-left).
                    if seg.shape[0] < 3:
                        continue

                    # Flip Y to convert to image coordinates (origin top-left).
                    # y_img = height - 1 - y_mpl
                    x_coords = seg[:, 0].astype(np.float64, copy=False)
                    y_coords = seg[:, 1].astype(np.float64, copy=False)
                    y_img = (height - 1.0) - y_coords

                    contour_points: Contour = [(float(xc), float(yc)) for xc, yc in zip(x_coords, y_img)]

                    # Filter out tiny contours by area
                    if _contour_area(contour_points) >= MIN_CONTOUR_AREA:
                        level_contours.append(contour_points)

            contours_by_level[int(level)] = level_contours

        # Close the figure to free memory
        plt.close(fig)

        # Validate at least one contour was found
        total_contours = sum(len(v) for v in contours_by_level.values())
        if total_contours == 0:
            raise EmptyContourError(levels)

        return contours_by_level

    except EmptyContourError:
        # Re-raise empty contour errors
        raise
    except Exception as e:
        # Close any open figures in case of error
        try:
            plt.close("all")
        except Exception:
            pass
        raise ContourExtractionError(f"Error extracting contours: {e}") from e


def _contour_area(contour: Contour) -> float:
    """
    Calculate the area of a contour using the shoelace formula.

    Args:
        contour: List of (x, y) coordinate tuples

    Returns:
        Absolute area of the contour
    """
    if len(contour) < 3:
        return 0.0

    # Shoelace formula
    area = 0.0
    n = len(contour)

    for i in range(n):
        j = (i + 1) % n
        area += contour[i][0] * contour[j][1]
        area -= contour[j][0] * contour[i][1]

    return abs(area) / 2.0


def _contour_perimeter(contour: Contour) -> float:
    """
    Calculate the perimeter of a contour.

    Args:
        contour: List of (x, y) coordinate tuples

    Returns:
        Perimeter length
    """
    if len(contour) < 2:
        return 0.0

    perimeter = 0.0
    n = len(contour)

    for i in range(n):
        j = (i + 1) % n
        dx = contour[j][0] - contour[i][0]
        dy = contour[j][1] - contour[i][1]
        perimeter += float(np.hypot(dx, dy))

    return perimeter


def contour_statistics(contours_by_level: dict[int, Contours]) -> dict[str, object]:
    """
    Compute statistics about extracted contours.

    Args:
        contours_by_level: Dictionary of contours by level

    Returns:
        Dictionary with contour statistics
    """
    stats: dict[str, object] = {
        "total_contours": 0,
        "contours_by_level": {},
        "total_area": 0.0,
        "total_perimeter": 0.0,
        "mean_area": 0.0,
        "mean_perimeter": 0.0,
    }

    all_areas: list[float] = []
    all_perimeters: list[float] = []

    for level, contours in contours_by_level.items():
        level_stats: dict[str, object] = {
            "count": len(contours),
            "areas": [],
            "perimeters": [],
            "total_area": 0.0,
            "total_perimeter": 0.0,
            "mean_area": 0.0,
            "mean_perimeter": 0.0,
        }

        for contour in contours:
            area = _contour_area(contour)
            perimeter = _contour_perimeter(contour)

            (level_stats["areas"]).append(area)               # type: ignore[index]
            (level_stats["perimeters"]).append(perimeter)     # type: ignore[index]
            level_stats["total_area"] = float(level_stats["total_area"]) + area  # type: ignore[assignment]
            level_stats["total_perimeter"] = float(level_stats["total_perimeter"]) + perimeter  # type: ignore[assignment]

            all_areas.append(area)
            all_perimeters.append(perimeter)

        count = int(level_stats["count"])                     # type: ignore[assignment]
        if count > 0:
            level_stats["mean_area"] = float(level_stats["total_area"]) / count  # type: ignore[index,assignment]
            level_stats["mean_perimeter"] = float(level_stats["total_perimeter"]) / count  # type: ignore[index,assignment]
        else:
            level_stats["mean_area"] = 0.0
            level_stats["mean_perimeter"] = 0.0

        (stats["contours_by_level"]).__setitem__(level, level_stats)  # type: ignore[assignment]
        stats["total_contours"] = int(stats["total_contours"]) + count  # type: ignore[assignment]

    # Overall statistics
    if all_areas:
        stats["total_area"] = float(np.sum(all_areas))
        stats["total_perimeter"] = float(np.sum(all_perimeters))
        stats["mean_area"] = float(stats["total_area"]) / len(all_areas)          # type: ignore[assignment]
        stats["mean_perimeter"] = float(stats["total_perimeter"]) / len(all_perimeters)  # type: ignore[assignment]

    return stats


def simplify_contours(
    contours_by_level: dict[int, Contours], tolerance: float = 1.0
) -> dict[int, Contours]:
    """
    Simplify contours by removing redundant points using Douglas-Peucker algorithm.

    Args:
        contours_by_level: Dictionary of contours by level
        tolerance: Simplification tolerance (higher = more simplification)

    Returns:
        Dictionary with simplified contours

    Raises:
        ContourExtractionError: If simplification fails
    """
    try:
        simplified: dict[int, Contours] = {}

        for level, contours in contours_by_level.items():
            simplified_contours: Contours = []

            for contour in contours:
                if len(contour) <= 2:
                    simplified_contours.append(contour)
                    continue

                # Convert to numpy array for processing
                points = np.asarray(contour, dtype=np.float64)

                # Apply Douglas-Peucker simplification
                simplified_points = _douglas_peucker(points, tolerance)

                # Convert back to list of tuples
                simplified_contour = [(float(x), float(y)) for x, y in simplified_points]
                simplified_contours.append(simplified_contour)

            simplified[level] = simplified_contours

        return simplified

    except Exception as e:
        raise ContourExtractionError(f"Error simplifying contours: {e}") from e


def _douglas_peucker(points: np.ndarray, tolerance: float) -> np.ndarray:
    """
    Simplify a curve using the Douglas-Peucker algorithm.

    Args:
        points: Array of shape (N, 2) with (x, y) coordinates
        tolerance: Simplification tolerance

    Returns:
        Simplified array of points
    """
    if len(points) <= 2:
        return points

    # Find the point with maximum distance from the line between first and last
    first = points[0]
    last = points[-1]
    max_dist = 0.0
    max_idx = 0

    for i in range(1, len(points) - 1):
        dist = _point_line_distance(points[i], first, last)
        if dist > max_dist:
            max_dist = dist
            max_idx = i

    # If max distance is greater than tolerance, recursively simplify
    if max_dist > tolerance:
        # Recursively simplify the two segments
        left_simplified = _douglas_peucker(points[: max_idx + 1], tolerance)
        right_simplified = _douglas_peucker(points[max_idx:], tolerance)

        # Combine results (remove duplicate point at junction)
        return np.vstack([left_simplified[:-1], right_simplified])
    else:
        # All points are within tolerance, return just endpoints
        return np.array([first, last], dtype=np.float64)


def _point_line_distance(point: np.ndarray, line_start: np.ndarray, line_end: np.ndarray) -> float:
    """
    Calculate perpendicular distance from a point to a line segment.

    Args:
        point: Point coordinates (x, y)
        line_start: Line start coordinates (x, y)
        line_end: Line end coordinates (x, y)

    Returns:
        Perpendicular distance
    """
    line_vec = line_end - line_start
    point_vec = point - line_start

    line_len_sq = float(np.dot(line_vec, line_vec))
    if line_len_sq == 0.0:
        # Line is actually a point
        return float(np.linalg.norm(point_vec))

    # Project point onto the segment
    t = float(np.dot(point_vec, line_vec) / line_len_sq)

    if t < 0.0:
        return float(np.linalg.norm(point_vec))
    if t > 1.0:
        return float(np.linalg.norm(point - line_end))

    projection_point = line_start + t * line_vec
    return float(np.linalg.norm(point - projection_point))
