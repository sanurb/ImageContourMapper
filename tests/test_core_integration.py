"""
Integration tests for core processing pipeline.

Tests the complete workflow from image input to contour extraction.
"""

import numpy as np
import pytest

from contour_map.core import canny_edges, extract_isocontours, gaussian_blur, grad_mag_dir, sobel_gradients
from contour_map.pipeline import process, ProcessingParams
from contour_map.types import ImageArray


def create_test_image() -> ImageArray:
    """Create a simple test image with known patterns."""
    # Create a 100x100 image with concentric squares
    size = 100
    image = np.zeros((size, size), dtype=np.uint8)

    # Add nested squares with different intensities
    for i, intensity in enumerate([64, 128, 192, 255]):
        start = i * 10
        end = size - i * 10
        image[start:end, start:end] = intensity

    return image


def test_gaussian_blur():
    """Test Gaussian blur functionality."""
    image = create_test_image()

    # Test with different sigma values
    blurred_0 = gaussian_blur(image, 0.0)  # No blur
    blurred_1 = gaussian_blur(image, 1.0)  # Light blur
    blurred_3 = gaussian_blur(image, 3.0)  # Heavy blur

    # No blur should be identical
    np.testing.assert_array_equal(blurred_0, image)

    # Blur should reduce high-frequency content
    assert np.std(blurred_1) < np.std(image)
    assert np.std(blurred_3) < np.std(blurred_1)


def test_sobel_gradients():
    """Test Sobel gradient computation."""
    image = create_test_image()

    # Compute gradients
    grad_x, grad_y = sobel_gradients(image, 3)

    # Check output shapes and types
    assert grad_x.shape == image.shape
    assert grad_y.shape == image.shape
    assert grad_x.dtype == np.float32
    assert grad_y.dtype == np.float32

    # Gradients should be non-zero (we have edges)
    assert np.abs(grad_x).max() > 0
    assert np.abs(grad_y).max() > 0


def test_gradient_magnitude_direction():
    """Test gradient magnitude and direction computation."""
    image = create_test_image()
    grad_x, grad_y = sobel_gradients(image, 3)

    # Compute magnitude and direction
    magnitude, direction = grad_mag_dir(grad_x, grad_y)

    # Check output properties
    assert magnitude.shape == image.shape
    assert direction.shape == image.shape
    assert magnitude.dtype == np.float32
    assert direction.dtype == np.float32

    # Magnitude should be non-negative
    assert np.all(magnitude >= 0)

    # Direction should be in [-π, π]
    assert np.all(direction >= -np.pi)
    assert np.all(direction <= np.pi)


def test_canny_edges():
    """Test Canny edge detection."""
    image = create_test_image()

    # Apply Canny edge detection
    edges = canny_edges(image, 50, 150)

    # Check output properties
    assert edges.shape == image.shape
    assert edges.dtype == np.uint8

    # Edges should be binary (0 or 255)
    unique_values = np.unique(edges)
    assert len(unique_values) <= 2
    assert all(val in [0, 255] for val in unique_values)

    # Should detect some edges
    assert np.sum(edges > 0) > 0


def test_contour_extraction():
    """Test contour extraction."""
    image = create_test_image()
    levels = [64, 128, 192]

    # Extract contours
    contours_by_level = extract_isocontours(image, levels)

    # Check output structure
    assert isinstance(contours_by_level, dict)
    assert all(level in contours_by_level for level in levels)

    # Each level should have some contours
    for level in levels:
        contours = contours_by_level[level]
        assert isinstance(contours, list)

        # Check contour format
        for contour in contours:
            assert isinstance(contour, list)
            assert len(contour) > 0

            # Each point should be (x, y) tuple
            for point in contour:
                assert isinstance(point, tuple)
                assert len(point) == 2
                assert isinstance(point[0], (int, float))
                assert isinstance(point[1], (int, float))


def test_full_pipeline():
    """Test complete processing pipeline."""
    image = create_test_image()

    # Create processing parameters
    params = ProcessingParams(
        sigma=1.0,
        sobel_ksize=3,
        canny_low=50,
        canny_high=150,
        levels=[64, 128, 192]
    )

    # Process image
    result = process(image, params)

    # Check result structure
    assert result.original.shape == image.shape
    assert result.smoothed.shape == image.shape
    assert result.gradient_magnitude.shape == image.shape
    assert result.edges.shape == image.shape

    # Check contours
    assert isinstance(result.contours_by_level, dict)
    assert len(result.contours_by_level) == 3  # Three levels

    # Check metadata
    assert result.params == params
    assert result.image_shape == image.shape
    assert result.processing_time_ms > 0
    assert result.total_contours > 0


def test_processing_params_validation():
    """Test processing parameter validation."""
    # Valid parameters should work
    valid_params = ProcessingParams(
        sigma=1.0,
        sobel_ksize=3,
        canny_low=50,
        canny_high=150,
        levels=[50, 100, 150]
    )
    assert valid_params.sigma == 1.0

    # Invalid sigma should raise error
    with pytest.raises(ValueError):
        ProcessingParams(sigma=-1.0)

    # Invalid sobel_ksize should raise error
    with pytest.raises(ValueError):
        ProcessingParams(sobel_ksize=4)  # Not in [3, 5, 7]

    # Invalid Canny thresholds should raise error
    with pytest.raises(ValueError):
        ProcessingParams(canny_low=150, canny_high=50)  # low > high

    # Invalid levels should raise error
    with pytest.raises(ValueError):
        ProcessingParams(levels=[300])  # > 255


def test_empty_image_handling():
    """Test handling of empty images."""
    empty_image = np.array([], dtype=np.uint8).reshape(0, 0)

    # Should raise appropriate errors
    with pytest.raises(Exception):  # Various functions should handle empty images
        gaussian_blur(empty_image, 1.0)


def test_different_image_sizes():
    """Test processing with different image sizes."""
    sizes = [(50, 50), (100, 200), (200, 100)]

    for height, width in sizes:
        # Create test image
        image = np.random.randint(0, 256, (height, width), dtype=np.uint8)

        # Basic processing should work
        blurred = gaussian_blur(image, 1.0)
        assert blurred.shape == (height, width)

        grad_x, grad_y = sobel_gradients(blurred, 3)
        assert grad_x.shape == (height, width)
        assert grad_y.shape == (height, width)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
