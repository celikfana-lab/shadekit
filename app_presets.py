from __future__ import annotations

from dataclasses import replace

from .config import ShadeConfig

LEVELS = {
    "LOW": (0.035, 0.03),
    "DEFAULT": (0.07, 0.1),
    "HIGH": (0.12, 0.2),
}

# render-quality slider 0..3 -> (eot, steps, penalty)
RENDER = {
    0: (1, 100, 1000),
    1: (2, 150, 500),
    2: (3, 300, 500),
    3: (6, 500, 800),
}


def paper_config(lr: float = 0.01) -> ShadeConfig:
    """Nightshade paper settings (arXiv:2310.13828, §5.3 and §6.1).

    Adam 500, LPIPS p=0.07, one text-only anchor per poison pair, 512x512
    square crops, no target mask.  ``paper_n``/``paper_pool`` are used by the
    dataset path for N_p anchors and the CLIP top-K prompt pool.

    The paper does not publish Adam's learning rate or the LPIPS penalty
    weight; 0.01 and 500 are explicit starting points.
    """
    return replace(
        ShadeConfig(),
        paper=True,
        paper_n=100,
        paper_pool=5000,
        paper_distance="l2sq",
        paper_square=True,
        steps=500,
        optimizer="adam",
        lr=lr,
        target_mode="txt2img",
        target_steps=50,
        mask=False,
        eot=1,
        lpips_budget=0.07,
        penalty=500.0,
        resize_roundtrip=False,
        clamp_factor=1.0,
    )


def app_config(level: str = "DEFAULT", render_quality: int = 0) -> ShadeConfig:
    """Exact app presets.

    Default GUI state is DEFAULT + render quality 0:
    LPIPS 0.07, lr 0.1, 100 steps, eot 1, penalty 1000.
    HIGH adds 200 steps, matching the shipped app.
    """
    level = level.upper()
    if level not in LEVELS:
        raise ValueError(f"level must be one of {sorted(LEVELS)}")
    if render_quality not in RENDER:
        raise ValueError(f"render_quality must be 0..3, got {render_quality}")
    budget, lr = LEVELS[level]
    eot, steps, penalty = RENDER[render_quality]
    if level == "HIGH":
        steps += 200
    return replace(
        ShadeConfig(),
        steps=steps,
        lr=lr,
        lpips_budget=budget,
        penalty=penalty,
        eot=eot,
        optimizer="pgd",
        mask=True,
    )
