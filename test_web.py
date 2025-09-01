#!/usr/bin/env python3
"""
Test script to verify the web interface can start properly.
"""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_imports():
    """Test that all required modules can be imported."""
    try:
        print("Testing imports...")

        # Test core modules
        from contour_map.core import gaussian_blur, sobel_gradients, canny_edges, extract_isocontours
        print("✅ Core modules imported successfully")

        # Test pipeline modules
        from contour_map.pipeline import load_config, process
        from contour_map.types import ProcessingParams
        print("✅ Pipeline modules imported successfully")

        # Test visualization modules
        from contour_map.viz import figure_original, create_empty_figure
        print("✅ Visualization modules imported successfully")

        # Test UI modules
        from contour_map.ui import create_app
        print("✅ UI modules imported successfully")

        return True

    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False


def test_app_creation():
    """Test that the Dash app can be created."""
    try:
        print("\nTesting app creation...")

        from contour_map.ui import create_app
        app = create_app(debug=False)

        print("✅ Dash app created successfully")
        print(f"   App title: {app.title}")
        print(f"   Layout defined: {app.layout is not None}")

        return True

    except Exception as e:
        print(f"❌ App creation error: {e}")
        return False


def main():
    """Main test function."""
    print("🧪 Testing Web Interface Components")
    print("=" * 40)

    success = True

    # Test imports
    success &= test_imports()

    # Test app creation
    success &= test_app_creation()

    if success:
        print("\n🎉 All tests passed! Web interface should work correctly.")
        print("\n🚀 To start the web interface:")
        print("   python3 run_web.py")
        print("   Then open: http://localhost:8050")
    else:
        print("\n❌ Some tests failed. Check the errors above.")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
