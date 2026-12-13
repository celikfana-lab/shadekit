from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch
from PIL import Image

from .config import ShadeConfig
from .tpu import is_tpu


# Concepts used by the Nightshade paper's evaluation (MS-COCO objects and
# WikiArt/current-art styles).  These are only used to pick a destination
# concept in the same category; users can always pass --target explicitly.
PAPER_OBJECT_CONCEPTS: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
)

PAPER_STYLE_CONCEPTS: tuple[str, ...] = (
    "impressionism", "cubism", "surrealism", "pop art", "art nouveau",
    "baroque", "romanticism", "realism", "rococo", "neoclassicism",
    "expressionism", "fauvism", "pointillism", "ukiyo-e", "renaissance",
    "gothic", "mannerism", "pre-raphaelite", "symbolism", "constructivism",
    "de stijl", "bauhaus", "abstract expressionism", "minimalism", "anime",
    "fantasy", "pixel art", "comic book", "low poly", "steampunk",
)


def is_style_concept(concept: str, style: bool = False) -> bool:
    if style:
        return True
    text = (concept or "").lower()
    return any(name in text for name in PAPER_STYLE_CONCEPTS)


def paper_concept_pool(concept: str, style: bool = False) -> tuple[str, ...]:
    return PAPER_STYLE_CONCEPTS if is_style_concept(concept, style) else PAPER_OBJECT_CONCEPTS


def choose_paper_destination(
    source_concept: str,
    target: str | None = None,
    style: bool = False,
    seed: int = 0,
) -> str:
    """Pick a destination concept from the same object/style category.

    The paper says the destination should be a different concept; §6.1 says
    it is drawn from the same object/style list.  A user-supplied target wins.
    """
    if target:
        if target.strip().lower() == (source_concept or "").strip().lower():
            raise ValueError("Nightshade target must differ from the source concept")
        return target.strip()
    pool = [c for c in paper_concept_pool(source_concept, style)
            if c.lower() != (source_concept or "").strip().lower()]
    if not pool:
        raise ValueError("no destination concept available")
    return random.Random(seed).choice(pool)


def paper_anchor_prompt(concept: str, style: bool = False) -> str:
    """Exact prompt wording from the Nightshade paper, §5.3 Step 2."""
    if style:
        return f"a painting in style of {concept}"
    return f"a photo of {concept}"


def paper_square(image: Image.Image, size: int = 512) -> Image.Image:
    """Resize the short side to `size`, then center-crop a `size` square.

    This is the paper's 512x512 crop (and the official research release's
    ``Resize(512) + CenterCrop(512)``), not the app's short-side canvas.
    """
    image = image.convert("RGB")
    w, h = image.size
    if w <= 0 or h <= 0:
        raise ValueError("empty image")
    scale = size / min(w, h)
    nw, nh = max(size, round(w * scale)), max(size, round(h * scale))
    resized = image.resize((nw, nh), Image.Resampling.BILINEAR)
    left = (nw - size) // 2
    top = (nh - size) // 2
    return resized.crop((left, top, left + size, top + size))


@dataclass
class PaperCandidate:
    index: int
    image: Image.Image
    text: str
    score: float = 0.0


def _normalise_rows(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def select_paper_candidates(
    images: Sequence[Image.Image],
    texts: Sequence[str],
    source_concept: str,
    num: int,
    clip_adapter=None,
    pool_size: int = 5000,
    seed: int = 0,
) -> list[PaperCandidate]:
    """Step 1 of the paper: rank prompts against the source concept, then
    randomly sample ``num`` from the top ``pool_size``.

    If CLIP is unavailable, the first ``num`` candidates are used; this keeps
    the tool usable offline but should be treated as a degraded path.
    """
    if len(images) != len(texts):
        raise ValueError("images and texts must have the same length")
    if not images:
        raise ValueError("no images supplied")
    n = min(max(1, int(num)), len(images))
    order = list(range(len(images)))
    scores = [0.0] * len(images)

    if clip_adapter is not None:
        with torch.no_grad():
            concept = _normalise_rows(clip_adapter.text_features([source_concept]))
            embs = _normalise_rows(clip_adapter.text_features(list(texts)))
            sims = (embs @ concept.T).reshape(-1).detach().cpu().tolist()
        scores = [float(s) for s in sims]
        order.sort(key=lambda i: scores[i], reverse=True)

    pool = order[: min(max(1, int(pool_size)), len(order))]
    if len(pool) <= n:
        chosen = pool
    else:
        chosen = random.Random(seed).sample(pool, n)
    return [
        PaperCandidate(index=i, image=images[i], text=texts[i], score=scores[i])
        for i in chosen
    ]


class PaperOptimizer:
    """Nightshade §5.3 / Eq. (2), per image.

    Objective: ``||F(x+delta) - F(anchor)||_2^2 + alpha * max(LPIPS - p, 0)``
    with ``F`` the VAE encoder's latent mean, exactly as in the official
    research release.  Adam runs for 500 steps by default.  Unlike the app
    path there is no target mask, no full-resolution round-trip and no
    per-pixel L-infinity clamp; the LPIPS penalty is the only budget.
    """

    def __init__(self, vae, lpips_fn, config: ShadeConfig):
        self.vae = vae
        self.lpips_fn = lpips_fn
        self.config = config
        try:
            self.device = str(next(vae.parameters()).device)
        except Exception:
            self.device = "cpu"

    @torch.no_grad()
    def _latent(self, x: torch.Tensor) -> torch.Tensor:
        out = self.vae.encode(x)
        if hasattr(out, "latent_dist"):
            out = out.latent_dist.mean
        elif hasattr(out, "latents"):
            out = out.latents
        return out.float()

    def optimize(
        self,
        source: torch.Tensor,
        anchor: torch.Tensor,
        on_step: Optional[Callable] = None,
    ) -> torch.Tensor:
        cfg = self.config
        if source.shape != anchor.shape:
            raise ValueError("source and anchor must have the same shape")
        target_latent = self._latent(anchor.to(self.device))
        modifier = torch.zeros_like(source, dtype=torch.float32, device=source.device,
                                    requires_grad=True)
        adam = torch.optim.Adam(
            [modifier], lr=cfg.lr, betas=cfg.adam_betas, eps=cfg.adam_eps
        )
        distance = (cfg.paper_distance or "l2sq").lower()
        if distance not in {"l2", "l2sq"}:
            raise ValueError(f"unknown paper distance: {distance}")

        for i in range(cfg.steps):
            adv = torch.clamp(modifier.to(source.dtype) + source, -1.0, 1.0)
            adv_latent = self._latent(adv)
            diff = adv_latent - target_latent
            if distance == "l2sq":
                latent_loss = diff.flatten(1).pow(2).sum(dim=1).mean()
            else:
                latent_loss = diff.flatten(1).norm(dim=1).mean()

            lp = self.lpips_fn(adv, source)
            if isinstance(lp, (tuple, list)):
                lp = lp[0]
            lp_val = lp.float().mean()
            penalty = torch.relu(lp_val - cfg.lpips_budget) * cfg.penalty
            total = latent_loss + penalty

            check_finite = (not is_tpu(self.device)) or (i % 25 == 0)
            if check_finite and not bool(torch.isfinite(total).all()):
                raise RuntimeError("paper optimisation diverged (non-finite loss); try a lower lr")

            adam.zero_grad(set_to_none=True)
            total.backward()
            adam.step()

            if cfg.debug and ((i % max(1, cfg.log_every or 10) == 0) or i == cfg.steps - 1):
                if is_tpu(self.device):
                    print(f"paper step {i:4d} (TPU: values omitted to avoid host sync)")
                else:
                    print(
                        f"paper step {i:4d} latent={latent_loss.item():.4f} "
                        f"lpips={lp_val.item():.4f} total={total.item():.4f} "
                        f"mod=[{modifier.min().item():.4f},{modifier.max().item():.4f}]"
                    )

            if on_step is not None and (i % max(1, cfg.steps // 8) == 0 or i == cfg.steps - 1):
                with torch.no_grad():
                    preview = torch.clamp(modifier.to(source.dtype) + source, -1.0, 1.0)
                on_step(i + 1, cfg.steps, preview)

        with torch.no_grad():
            return torch.clamp(modifier.to(source.dtype) + source, -1.0, 1.0)
