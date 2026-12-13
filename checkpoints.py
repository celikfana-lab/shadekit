from __future__ import annotations

import pickle
import warnings

import torch


def load_lpips_checkpoint(path: str, device: str = "cpu", dtype: torch.dtype = torch.float32):
    """Load a pickled LPIPS model such as the app's `lpips_fn.p`.

    WARNING: `pickle.load` executes arbitrary code.  Only point this at a file
    you trust (for example, the official checkpoint you downloaded yourself).
    The original app does exactly this via `pickle.load`/`torch.load`.
    """
    warnings.warn(
        "loading a pickled LPIPS checkpoint executes arbitrary code; only use a trusted file",
        RuntimeWarning,
        stacklevel=2,
    )
    with open(path, "rb") as f:
        model = pickle.load(f)
    if hasattr(model, "to"):
        model = model.to(device)
    if dtype != torch.float32 and hasattr(model, "to"):
        model = model.to(dtype)
    if hasattr(model, "eval"):
        model.eval()
    if hasattr(model, "requires_grad_"):
        model.requires_grad_(False)
    return model
