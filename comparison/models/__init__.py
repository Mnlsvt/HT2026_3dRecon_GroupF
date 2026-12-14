"""Feed-forward reconstruction models behind one interface (see base.py).

    from comparison.models import load_model
    model = load_model("vggt")                    # "vggt", "omega" (VGGT-Omega) or "da3"
    recon = model(frame_paths)                    # Recon: cameras, depth, confidence
    layers = model.cross_view_layers()            # for comparison/probe.py

The model packages are imported only when a model is loaded, so the app runs with just one installed.
"""

from __future__ import annotations

from .base import Batch, CrossViewLayer, ReconModel

MODELS = {
    "vggt": ("vggt", "VGGTModel"),
    "omega": ("vggt_omega", "VGGTOmegaModel"),
    "da3": ("da3", "DA3Model"),
}


def load_model(name: str, **kwargs) -> ReconModel:
    """Build a model wrapper by name; weights load lazily on first use (or call .load())."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    from importlib import import_module
    module, cls = MODELS[name]
    return getattr(import_module(f".{module}", __name__), cls)(**kwargs)


__all__ = ["Batch", "CrossViewLayer", "ReconModel", "MODELS", "load_model"]
