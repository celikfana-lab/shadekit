__version__ = "0.1.1"

"""Clean-room Nightshade-style image protection (SD-1.5 latent + LPIPS).

This is not a port of the proprietary binary; it is an independent
implementation of the method described in arXiv:2310.13828.
"""

from .config import ShadeConfig
from .core import (
    LatentOptimizer,
    apply_target_mask,
    composite_full_resolution,
    contain_image,
    fit_short_side,
    image_to_tensor,
    load_rgb,
    tensor_to_image,
)

__all__ = [
    "ShadeConfig",
    "LatentOptimizer",
    "apply_target_mask",
    "composite_full_resolution",
    "contain_image",
    "fit_short_side",
    "image_to_tensor",
    "load_rgb",
    "tensor_to_image",
]
