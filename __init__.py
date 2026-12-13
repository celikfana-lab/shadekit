__version__ = "0.2.0"

"""Clean-room Nightshade- and Glaze-style image protection.

Nightshade follows arXiv:2310.13828; Glaze app mode follows the reverse-
engineered 2.2 application path, and Glaze research mode follows the targeted
style-transfer method in arXiv:2302.04222.  This is not a port of either
proprietary binary.
"""

from .config import ShadeConfig
from .glaze_core import GlazeAppOptimizer
from .glaze_presets import glaze_app_config, glaze_research_config
from .paper_core import PaperOptimizer, paper_anchor_prompt, paper_square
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
    "GlazeAppOptimizer",
    "glaze_app_config",
    "glaze_research_config",
    "LatentOptimizer",
    "PaperOptimizer",
    "paper_anchor_prompt",
    "paper_square",
    "apply_target_mask",
    "composite_full_resolution",
    "contain_image",
    "fit_short_side",
    "image_to_tensor",
    "load_rgb",
    "tensor_to_image",
]
