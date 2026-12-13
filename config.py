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

    # Full Nightshade paper path.  ``paper`` selects the paper optimizer and
    # its square-crop / CLIP-prompt construction; ``paper_n`` is N_p (the
    # number of poison pairs), not a per-image knob.
    paper: bool = False
    paper_n: int = 100
    paper_pool: int = 5000
    paper_distance: str = "l2sq"          # paper Eq. (2): squared L2
    paper_square: bool = True

    # Family / method.  ``nightshade`` keeps the original target-concept
    # pipeline.  ``glaze`` selects the reverse-engineered 2.2 app path or the
    # paper-style targeted style path.
    family: str = "nightshade"          # "nightshade" or "glaze"
    glaze_mode: str = "app"             # "app" or "research"
    glaze_noise_timestep: int = 50
    glaze_eot_size: int = 512
    glaze_init_scale: float = 0.01
    glaze_lpips_grad_scale: float = 50.0
    glaze_lpips_grad_clip: float = 0.01
    glaze_style_candidates: tuple[str, ...] = (
        "an oil painting by Vincent van Gogh",
        "a cubist painting by Pablo Picasso",
        "an impressionist painting by Claude Monet",
        "a Renaissance portrait by Raphael",
        "a surrealist painting by Salvador Dali",
        "a watercolor landscape by J. M. W. Turner",
        "a woodblock print by Hokusai",
        "an Art Nouveau poster by Alphonse Mucha",
        "a pop art painting by Roy Lichtenstein",
        "a Baroque still life by Caravaggio",
        "a Japanese ukiyo-e print by Hiroshige",
        "a pointillist painting by Georges Seurat",
        "an expressionist painting by Edvard Munch",
        "a Fauvist painting by Henri Matisse",
        "a Gothic oil painting by Hieronymus Bosch",
        "a romantic landscape by Caspar David Friedrich",
    )

    @classmethod
    def app(cls, level: str = "DEFAULT", render_quality: int = 0) -> "ShadeConfig":
        from .app_presets import app_config

        return app_config(level, render_quality)

    @classmethod
    def paper(cls, lr: float = 0.01) -> "ShadeConfig":
        from .app_presets import paper_config

        return paper_config(lr=lr)

    @classmethod
    def glaze_app(cls, level: str = "DEFAULT", render_quality: int = 1) -> "ShadeConfig":
        from .glaze_presets import glaze_app_config

        return glaze_app_config(level, render_quality)

    @classmethod
    def glaze_research(cls, lr: float = 0.01) -> "ShadeConfig":
        from .glaze_presets import glaze_research_config

        return glaze_research_config(lr=lr)
