#!/usr/bin/env python3
"""
Simple web interface test without heavy dependencies.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_basic_imports():
    """Test basic imports without matplotlib."""
    try:
        print("Testing basic imports...")

        # Test if we can import the basic structure
        from contour_map.constants import ComponentIDs
        print("✅ Constants imported")

        from contour_map.types import ProcessingParams
        print("✅ Types imported")

        from contour_map.errors import ContourMapError
        print("✅ Errors imported")

        return True

    except Exception as e:
        print(f"❌ Import error: {e}")
        return False

def test_dash_components():
    """Test Dash component creation."""
    try:
        print("\nTesting Dash components...")

        import dash
        from dash import html, dcc
        print("✅ Dash imported")

        # Try to create a simple app
        app = dash.Dash(__name__)
        app.layout = html.Div([
            html.H1("Test"),
            dcc.Graph(figure={'data': [], 'layout': {}})
        ])
        print("✅ Simple Dash app created")

        return True

    except Exception as e:
        print(f"❌ Dash error: {e}")
        return False

def main():
    """Main test function."""
    print("🧪 Simple Web Interface Test")
    print("=" * 30)

    success = True
    success &= test_basic_imports()
    success &= test_dash_components()

    if success:
        print("\n✅ Basic components work!")
        print("📋 Missing dependencies may need to be installed:")
        print("   pip3 install matplotlib numpy opencv-python plotly dash dash-bootstrap-components")
    else:
        print("\n❌ Basic test failed")

    return 0 if success else 1

if __name__ == "__main__":
    exit(main())
