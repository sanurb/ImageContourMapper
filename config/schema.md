# Configuration Schema

This document describes the configuration schema for the contour mapping application.

## Configuration File Format

The configuration is stored in YAML format with the following structure:

## Parameters

### `sigma` (float)
- **Description**: Standard deviation for Gaussian smoothing kernel
- **Range**: >= 0.0
- **Default**: 1.0
- **Notes**: Higher values create more smoothing. Use 0.0 to disable smoothing.

### `sobel_ksize` (int)
- **Description**: Kernel size for Sobel gradient operator
- **Valid values**: 3, 5, 7
- **Default**: 3
- **Notes**: Larger kernels detect gradients over wider neighborhoods

### `canny_low` (int)
- **Description**: Lower threshold for Canny edge detection hysteresis
- **Range**: 0-255
- **Default**: 50
- **Notes**: Pixels with gradient magnitude below this value are not considered edges

### `canny_high` (int)
- **Description**: Upper threshold for Canny edge detection hysteresis
- **Range**: 0-255 (must be > canny_low)
- **Default**: 150
- **Notes**: Pixels with gradient magnitude above this value are strong edges

### `levels` (list[int])
- **Description**: Intensity levels for contour extraction
- **Range**: Each value must be 0-255
- **Default**: [50, 100, 150, 200]
- **Notes**: Contours will be extracted for each specified intensity level

### `downsample_for_preview` (bool)
- **Description**: Whether to downsample large images for UI preview
- **Default**: true
- **Notes**: Improves UI responsiveness for large images

### `export_dpi` (int)
- **Description**: DPI for raster image exports
- **Range**: > 0
- **Default**: 300
- **Notes**: Higher values create larger, higher-quality exports

### `export_quality` (int)
- **Description**: Quality setting for JPEG exports
- **Range**: 0-100
- **Default**: 95
- **Notes**: Higher values create larger files with better quality

### `max_image_size_mb` (int)
- **Description**: Maximum allowed image size in megabytes
- **Range**: > 0
- **Default**: 50
- **Notes**: Images larger than this will be rejected

### `cache_max_size` (int)
- **Description**: Maximum number of processing results to cache
- **Range**: > 0
- **Default**: 100
- **Notes**: Larger values use more memory but improve UI responsiveness

## Example Configuration

```yaml
# Processing parameters
sigma: 1.5
sobel_ksize: 5
canny_low: 30
canny_high: 120
levels: [25, 75, 125, 175, 225]

# UI settings
downsample_for_preview: true

# Export settings
export_dpi: 300
export_quality: 90

# Limits
max_image_size_mb: 100
cache_max_size: 50
```

## Validation Rules

1. `sigma >= 0.0`
2. `sobel_ksize in [3, 5, 7]`
3. `0 <= canny_low < canny_high <= 255`
4. All values in `levels` must be in range [0, 255]
5. `export_dpi > 0`
6. `0 <= export_quality <= 100`
7. `max_image_size_mb > 0`
8. `cache_max_size > 0`
