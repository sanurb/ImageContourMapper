#!/usr/bin/env python3
"""
Web Interface Launcher for Interactive Contour Mapping.

This script starts the Dash web application for interactive contour mapping.
"""

import sys
from pathlib import Path

# Configure matplotlib backend BEFORE any imports to prevent GUI issues
import matplotlib
matplotlib.use('Agg')

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from contour_map.ui import run_app


def main():
    """Main launcher function."""
    print("🎯 Interactive Contour Mapping - Web Interface")
    print("=" * 50)

    try:
        # Start the web application
        run_app(
            debug=False,  # Set to True for development
            host="127.0.0.1",
            port=8050
        )
    except KeyboardInterrupt:
        print("\n👋 Shutting down web server...")
    except Exception as e:
        print(f"❌ Error starting web server: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
