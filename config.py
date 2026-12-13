from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ShadeConfig:
    """Knobs for the latent-space poison optimiser.

    Defaults follow the Nightshade paper's LPIPS budget (0.07) but use the
    PGD-style update from the shipped app rather than Adam.  ``steps=200`` is a
    speed/quality compromise; the paper used 500.
    """

    steps: int = 100
    lr: float = 0.1
    lpips_budget: float = 0.07
    penalty: float = 1000.0
    eot: int = 1
    optimizer: str = "pgd"          # "pgd" (app) or "adam" (paper)
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    clamp_factor: float = 1.3
    mask: bool = True
    lpips_every: int = 1
    resize_roundtrip: bool = True
    mask_threshold: float = 0.3
    mask_min_fraction: float = 0.05
    mask_max_fraction: float = 0.3
    size: int = 512
    target_mode: str = "img2img"          # "img2img" (app) or "txt2img" (paper)
    target_strength: float = 0.8
    target_steps: int = 30
    target_candidates: tuple[str, ...] = (
        "cat", "dog", "car", "bird", "flower", "house", "person",
        "boat", "tree", "food", "horse", "building", "mountain", "face",
    )
    seed: int = 0
    log_every: int = 0
    debug: bool = False

    @classmethod
    def app(cls, level: str = "DEFAULT", render_quality: int = 0) -> "ShadeConfig":
        from .app_presets import app_config

        return app_config(level, render_quality)

    @classmethod
    def paper(cls, lr: float = 0.01) -> "ShadeConfig":
        from .app_presets import paper_config

        return paper_config(lr=lr)
