#!/usr/bin/env python3
"""
Interactive Contour Mapping - Main Entry Point

This script demonstrates the contour mapping functionality with a simple example.
For the full CLI interface, use: python -m cli.main
"""

# Configure matplotlib backend BEFORE any imports to prevent GUI issues
import matplotlib
matplotlib.use('Agg')

import numpy as np
from pathlib import Path

# Add src to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent / "src"))

from contour_map.pipeline import load_config, process
from contour_map.io import write_png
from contour_map.types import ProcessingParams


def create_sample_image() -> np.ndarray:
    """Create a sample synthetic image for demonstration."""
    # Create a 200x200 image with some interesting patterns
    size = 200
    image = np.zeros((size, size), dtype=np.uint8)

    # Add concentric circles
    center = size // 2
    y, x = np.ogrid[:size, :size]

    for radius, intensity in [(30, 100), (60, 150), (90, 200)]:
        mask = (x - center)**2 + (y - center)**2 <= radius**2
        image[mask] = intensity

    # Add some noise
    noise = np.random.randint(0, 20, (size, size), dtype=np.uint8)
    image = np.clip(image.astype(int) + noise, 0, 255).astype(np.uint8)

    return image


def main():
    """Main demonstration function."""
    print("🎯 Interactive Contour Mapping Demo")
    print("=" * 40)

    try:
        # Create sample image
        print("📸 Creating sample image...")
        sample_image = create_sample_image()

        # Save sample image
        sample_path = Path("data/samples/demo_image.png")
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        write_png(sample_path, sample_image)
        print(f"   Saved to: {sample_path}")

        # Create processing parameters
        print("\n⚙️  Setting up processing parameters...")
        params = ProcessingParams(
            sigma=1.0,
            sobel_ksize=3,
            canny_low=50,
            canny_high=150,
            levels=[75, 125, 175, 225]
        )
        print(f"   Sigma: {params.sigma}")
        print(f"   Canny thresholds: {params.canny_low}-{params.canny_high}")
        print(f"   Contour levels: {params.levels}")

        # Process image
        print("\n🔄 Processing image...")
        result = process(sample_image, params)

        print(f"   ✅ Processing completed in {result.processing_time_ms:.1f}ms")
        print(f"   📊 Found {result.total_contours} contours")
        print(f"   📈 Contours by level: {result.contour_counts_by_level}")

        # Save results
        output_dir = Path("data/outputs")
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save processed images
        write_png(output_dir / "demo_smoothed.png", result.smoothed)
        write_png(output_dir / "demo_gradient.png", result.gradient_magnitude.astype(np.uint8))
        write_png(output_dir / "demo_edges.png", result.edges)

        print(f"\n💾 Results saved to: {output_dir}")
        print("   - demo_smoothed.png (Gaussian smoothed)")
        print("   - demo_gradient.png (Gradient magnitude)")
        print("   - demo_edges.png (Canny edges)")

        print("\n🎉 Demo completed successfully!")
        print("\n📚 Next steps:")
        print("   - Try the CLI: python -m cli.main run --input data/samples/demo_image.png")
        print("   - Start the web UI: python -m contour_map.ui.app (when implemented)")
        print("   - Explore the configuration: config/default.yaml")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
