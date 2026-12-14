"""Model comparison (VGGT-1B, VGGT-Omega, Depth Anything 3): model wrappers, attention probe, metrics.

Kept apart from the app (backend/, frontend/): it only reads the app's `pipeline.reconstruct.Recon`
and `pipeline.device`, and the app never imports it. See comparison/README.md.
"""
import sys
from pathlib import Path

_BACKEND = str(Path(__file__).resolve().parent.parent / "backend")
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)  # so `import pipeline` (the app's package) works from anywhere
