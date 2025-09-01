# Interactive Contour Mapping

A comprehensive toolkit for extracting and visualizing contours and edges from grayscale images, with both interactive web interface and command-line batch processing capabilities.

## Features

- **Interactive Web Interface**: Built with Dash/Plotly for real-time parameter tuning
- **Robust Image Processing**: Gaussian smoothing, Sobel gradients, Canny edge detection
- **Contour Extraction**: Level-set based contour extraction with customizable intensity levels
- **Multiple Export Formats**: PNG (raster), SVG (vector), JSON (structured data)
- **Command-Line Interface**: Batch processing with YAML configuration
- **Caching System**: In-memory caching for improved UI responsiveness
- **Type Safety**: Full mypy compliance with comprehensive type annotations

## Mathematical Foundation

The processing pipeline follows this sequence:

1. **Smoothing**: $I' = I * G_{\sigma}$ (Gaussian convolution)
2. **Gradients**: Sobel operators for $G_x$, $G_y$, magnitude $\|G\|$, direction $\theta$
3. **Edges**: Canny edge detection with hysteresis thresholding
4. **Contours**: Level-set extraction $\mathcal{L}_{c} = \{(x,y) \mid I'(x,y)=c\}$

## Installation

```bash
# Clone repository
git clone <repository-url>
cd ImageContourMapper

# Install dependencies
pip install -e .

# For development
pip install -e ".[dev]"
```

## Quick Start

### Web Interface

```bash
# Option 1: Use the launcher script
python run_web.py

# Option 2: Direct module execution
python -m contour_map.ui.app

# Option 3: With custom host/port
python run_web.py --host 0.0.0.0 --port 8080
```

Navigate to `http://localhost:8050` to access the interactive interface with:
- **Drag & drop image upload**
- **Real-time parameter adjustment**
- **Interactive visualizations** (Original, Gradient, Edges, Overlay, Comparison)
- **Export capabilities** (PNG, SVG, JSON)
- **Processing status** and statistics

### Command Line

```bash
# Process single image with defaults
contour-map run --input image.png

# Process with custom configuration
contour-map run --input image.png --config config.yaml --outdir results/

# Batch process multiple images
contour-map batch "images/*.png" --config config.yaml
```

## Configuration

Create a YAML configuration file:

```yaml
# Gaussian smoothing (>= 0.0)
sigma: 1.0

# Sobel kernel size (3, 5, or 7)
sobel_ksize: 3

# Canny thresholds (0-255, low < high)
canny_low: 50
canny_high: 150

# Contour levels (0-255)
levels: [50, 100, 150, 200]

# Preview settings
downsample_for_preview: true
```

## API Usage

```python
from contour_map import ProcessingParams, process
from contour_map.io import read_grayscale

# Load image
image = read_grayscale("image.png")

# Configure processing
params = ProcessingParams(
    sigma=1.5,
    canny_low=30,
    canny_high=120,
    levels=[75, 150, 225]
)

# Process
result = process(image, params)

# Access results
contours = result.contours_by_level
edges = result.edges
gradient = result.gradient_magnitude
```

## Export Formats

### PNG Export
Raster images with overlaid contours and optional edge/gradient layers.

### SVG Export
Vector graphics with contours as scalable paths, including:
- Separate groups for each intensity level
- Customizable stroke colors and widths
- Optional background image inclusion
- Embedded metadata

### JSON Export
Structured data format with:
```json
{
  "schema_version": "1.0",
  "image_info": {...},
  "processing_params": {...},
  "contours": [
    {
      "level": 100,
      "points": [{"x": 10.5, "y": 20.3}, ...]
    }
  ],
  "statistics": {...}
}
```

## Architecture

```
src/contour_map/
├── core/           # Image processing algorithms
├── io/             # File I/O and export functions
├── pipeline/       # Orchestration and caching
├── viz/            # Plotly visualization
├── ui/             # Dash web interface
└── types.py        # Type definitions
```

## Development

### Code Quality
- **Type Safety**: Full mypy compliance
- **Linting**: Ruff for code style and error detection
- **Testing**: pytest with comprehensive coverage
- **Pre-commit**: Automated quality checks

### Testing
```bash
# Run tests
pytest

# With coverage
pytest --cov=contour_map

# Specific test types
pytest -m unit
pytest -m integration
```

### Contributing
1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all quality checks pass
5. Submit a pull request

## Performance

- **Caching**: Automatic result caching for UI responsiveness
- **Vectorization**: NumPy/OpenCV operations for speed
- **Memory Management**: Configurable cache sizes and image downsampling
- **Batch Processing**: Parallel processing support for multiple images

## Requirements

- Python 3.9+
- NumPy, OpenCV, matplotlib
- Plotly, Dash for web interface
- Typer for CLI
- Pydantic for configuration validation

## License

MIT License - see LICENSE file for details.

## Troubleshooting

### Common Issues

**Large Images**: Use `downsample_for_preview: true` and adjust `max_image_size_mb`

**Memory Usage**: Reduce `cache_max_size` or process smaller batches

**Performance**: Lower `sigma` values and fewer `levels` for faster processing

**UI Responsiveness**: Enable preview downsampling and check cache settings

### Getting Help

- Check the configuration schema in `config/schema.md`
- Review example configurations in `config/`
- Examine test files for usage patterns
- Submit issues on the repository
