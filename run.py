#!/usr/bin/env python3
"""
PixelForge - Image Processing Lab
Run: python run.py
Then open: http://localhost:5000
"""
import subprocess, sys, os

print("""
╔═══════════════════════════════════════╗
║         PIXELFORGE v1.0               ║
║    Image Processing Laboratory        ║
╠═══════════════════════════════════════╣
║  Starting server on port 5000...      ║
║  Open: http://localhost:5000          ║
╚═══════════════════════════════════════╝
""")

# Check deps
try:
    import flask, PIL, numpy, scipy, cv2
    print("✓ All dependencies available")
except ImportError as e:
    print(f"✗ Missing dependency: {e}")
    print("Run: pip install flask pillow numpy scipy scikit-image opencv-python-headless")
    sys.exit(1)

os.chdir(os.path.dirname(os.path.abspath(__file__)))
from app import app
app.run(debug=False, host='0.0.0.0', port=5000)
