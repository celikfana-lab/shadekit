from __future__ import annotations

from dataclasses import replace

from .config import ShadeConfig

# Glaze 2.2 app presets.  These are the values recovered from the shipped
# opt.py / utils.py bytecode, not the paper's p=0.05 setting.
GLAZE_LEVELS = {
    "LOW": (0.012, 0.01),
    "DEFAULT": (0.022, 0.01),
    "HIGH": (0.07, 0.03),
}

# render-quality slider 0..3 -> (eot, steps)
GLAZE_RENDER = {
    0: (1, 80),
    1: (1, 150),
    2: (2, 150),
    3: (2, 300),
}


def glaze_app_config(level: str = "DEFAULT", render_quality: int = 1) -> ShadeConfig:
    """Exact Glaze 2.2 GUI app preset.

    The shipped app is untargeted: it maximises the VAE/diffusion round-trip
    distance from the original, with an LPIPS clamp.  It does not use a target
    concept or style.
    """
    level = level.upper()
    if level not in GLAZE_LEVELS:
        raise ValueError(f"level must be one of {sorted(GLAZE_LEVELS)}")
    if render_quality not in GLAZE_RENDER:
        raise ValueError(f"render_quality must be 0..3, got {render_quality}")
    budget, lr = GLAZE_LEVELS[level]
    eot, steps = GLAZE_RENDER[render_quality]
    if level == "HIGH":
        steps += 50
    return replace(
        ShadeConfig(),
        family="glaze",
        glaze_mode="app",
        steps=steps,
        lr=lr,
        lpips_budget=budget,
        eot=eot,
        optimizer="pgd",
        mask=False,
        target_mode="none",
        penalty=0.0,
        clamp_factor=1.0,
        glaze_eot_size=512,
    )


def glaze_research_config(lr: float = 0.01) -> ShadeConfig:
    """Paper-style Glaze: targeted style transfer + Adam.

    The paper does not publish Adam's learning rate, so ``lr`` is a starting
    point.  Unlike the shipped 2.2 app, this mode actually builds a
    style-transferred target image and matches its latent.
    """
    return replace(
        ShadeConfig(),
        family="glaze",
        glaze_mode="research",
        steps=500,
        optimizer="adam",
        lr=lr,
        lpips_budget=0.05,
        penalty=500.0,
        eot=1,
        mask=False,
        target_mode="img2img",
        target_steps=30,
        target_strength=0.8,
        clamp_factor=1.0,
        glaze_eot_size=512,
    )
