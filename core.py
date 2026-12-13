from __future__ import annotations

import random
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .config import ShadeConfig
from .tpu import is_tpu

try:
    from torchvision.transforms import Resize as _TVResize
except Exception:  # torchvision optional / ABI mismatch
    _TVResize = None


# ---------------------------------------------------------------------------
# image helpers
# ---------------------------------------------------------------------------

def load_rgb(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def fit_short_side(img: Image.Image, size: int = 512) -> Image.Image:
    """Resize so the shorter side is `size`, preserving aspect ratio."""
    w, h = img.size
    if w < h:
        new_w, new_h = size, max(1, round(h * size / w))
    else:
        new_w, new_h = max(1, round(w * size / h)), size
    if (new_w, new_h) == (w, h):
        return img
    return img.resize((new_w, new_h), Image.Resampling.BILINEAR)


def contain_image(img: Image.Image, size: int = 512) -> tuple[Image.Image, tuple[int, int]]:
    """Fit an image inside a black square, preserving aspect (app-style)."""
    w, h = img.size
    scale = min(size / w, size / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(resized, (0, 0))
    return canvas, (nw, nh)


def image_to_tensor(img: Image.Image, device: str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return t.to(device=device, dtype=dtype)


def tensor_to_image(t: torch.Tensor) -> Image.Image:
    t = torch.nan_to_num(t.detach().float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1, 1)
    if t.dim() == 4:
        t = t[0]
    arr = ((t.cpu().numpy().transpose(1, 2, 0) + 1.0) * 127.5).round()
    return Image.fromarray(arr.astype(np.uint8))


def composite_full_resolution(full_img: Image.Image, source: torch.Tensor, adv: torch.Tensor) -> Image.Image:
    """Add a 512-ish perturbation to the original full-resolution image.

    The perturbation is the difference between the optimised and source tensors
    after resizing both back to the original size.  This mirrors the shipped
    app and keeps the original resolution.
    """
    size = full_img.size
    src = tensor_to_image(source).resize(size, Image.Resampling.BILINEAR)
    adv_img = tensor_to_image(adv).resize(size, Image.Resampling.BILINEAR)
    delta = np.asarray(adv_img, dtype=np.float32) - np.asarray(src, dtype=np.float32)
    out = np.asarray(full_img, dtype=np.float32) + delta
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def perturbation_preview(source: torch.Tensor, adv: torch.Tensor, gain: float = 8.0) -> Image.Image:
    """Visualise the invisible perturbation as a signed, amplified RGB image.

    Gray is no change; coloured pixels are the added/removed signal.  This is
    for the UI only; it does not alter the optimization.
    """
    delta = (adv.float() - source.float())
    vis = (delta * gain * 0.5 + 0.5).clamp(0, 1)
    if vis.dim() == 4:
        vis = vis[0]
    arr = (vis.permute(1, 2, 0).detach().cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def perturbation_stats(source: torch.Tensor, adv: torch.Tensor) -> dict:
    """Plain numbers for the UI's "what noise is being added?" panel."""
    delta = (adv.float() - source.float()).abs()
    return {
        "max": float(delta.max().item()),
        "rms": float(delta.pow(2).mean().sqrt().item()),
        "fraction": float((delta.mean(dim=1) > (1.0 / 255.0)).float().mean().item()),
    }


def apply_target_mask(source: torch.Tensor, target: torch.Tensor, cfg) -> torch.Tensor:
    """Keep the target only where it differs from the source.

    This is the app's mask: per-pixel |sum_channel(source-target)| > 0.3.
    If the changed fraction is < 5% or > 30%, fall back to the full target.
    """
    diff = (source - target).sum(dim=1, keepdim=True)
    mask = (diff.abs() > cfg.mask_threshold).to(target.dtype)
    mask = mask.expand(-1, 3, -1, -1)
    fraction = mask.mean()
    if fraction > cfg.mask_max_fraction or fraction < cfg.mask_min_fraction:
        mask = torch.ones_like(mask)
    return target * mask + (1.0 - mask) * source


# ---------------------------------------------------------------------------
# optimiser
# ---------------------------------------------------------------------------

class LatentOptimizer:
    """VAE-latent + LPIPS optimiser with the app's PGD update.

    Optimisations vs. the decompiled implementation:
      * target latents are encoded once and cached per crop offset;
      * EOT crops are batched into one VAE call;
      * no per-step host sync unless ``log_every`` is set;
      * optional channels-last / torch.compile-friendly encode hook.
    """

    def __init__(self, vae, lpips_fn, config: ShadeConfig):
        self.vae = vae
        self.lpips_fn = lpips_fn
        try:
            self.device = str(next(vae.parameters()).device)
        except Exception:
            self.device = "cpu"
        self.config = config
        self._target_cache: Dict[int, torch.Tensor] = {}
        self._long_width: bool = False
        self._r_range: int = 0

    # -- model plumbing -----------------------------------------------------

    def _latent(self, x: torch.Tensor) -> torch.Tensor:
        out = self.vae.encode(x)
        if hasattr(out, "latent_dist"):
            out = out.latent_dist.mean
        elif hasattr(out, "latents"):
            out = out.latents
        return out

    @torch.no_grad()
    def _target_latent(self, target: torch.Tensor, offset: int) -> torch.Tensor:
        cached = self._target_cache.get(offset)
        if cached is not None:
            return cached
        crop = self._crop(target, offset)
        lat = self._latent(crop)
        self._target_cache[offset] = lat
        return lat

    def _crop(self, x: torch.Tensor, offset: int) -> torch.Tensor:
        if self._r_range == 0:
            return x
        if self._long_width:
            return x[:, :, :, offset:offset + self.config.size]
        return x[:, :, offset:offset + self.config.size, :]

    def _setup_geometry(self, source: torch.Tensor) -> None:
        h, w = source.shape[-2], source.shape[-1]
        s = self.config.size
        if h == s and w == s:
            self._r_range = 0
            self._long_width = False
        elif w > s and h == s:
            self._r_range = w - s
            self._long_width = True
        elif h > s and w == s:
            self._r_range = h - s
            self._long_width = False
        else:
            raise ValueError(f"expected one side {s}, got {h}x{w}")

    # -- main loop ----------------------------------------------------------

    def optimize(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        full_size: tuple[int, int] | None = None,
        on_step: Optional[Callable] = None,
    ) -> torch.Tensor:
        cfg = self.config
        if source.shape != target.shape:
            raise ValueError("source and target must have the same shape")
        if cfg.mask:
            target = apply_target_mask(source, target, cfg)
        self._setup_geometry(source)
        self._target_cache.clear()

        if cfg.seed is not None:
            random.seed(cfg.seed)
            torch.manual_seed(cfg.seed)

        eot = 1 if self._r_range == 0 else max(1, cfg.eot)
        base = source
        opt_name = cfg.optimizer.lower()
        if opt_name not in ("pgd", "adam"):
            raise ValueError(f"unknown optimizer: {cfg.optimizer}")
        # Keep the master perturbation in float32 for BOTH optimisers.  The
        # fp16 VAE can return a finite forward pass but a norm of the 4x64x64
        # latent easily overflows fp16, and a raw fp16 PGD update can turn the
        # whole loss non-finite on the first step (seen on T4).
        mod_dtype = torch.float32
        modifier = torch.zeros_like(source, dtype=mod_dtype, requires_grad=True)
        budget = cfg.lpips_budget
        adam = None
        if opt_name == "adam":
            adam = torch.optim.Adam(
                [modifier], lr=cfg.lr, betas=cfg.adam_betas, eps=cfg.adam_eps
            )

        for i in range(cfg.steps):
            step_size = cfg.lr - (cfg.lr - cfg.lr / 100.0) / cfg.steps * i
            offsets = [random.randrange(self._r_range) for _ in range(eot)] if self._r_range else [0] * eot

            tgt = torch.cat([self._target_latent(target, off) for off in offsets], dim=0)
            adv_full = torch.clamp(modifier.to(base.dtype) + base, -1, 1)
            adv_for_latent = adv_full
            if full_size is not None and cfg.resize_roundtrip:
                if _TVResize is not None and not is_tpu(self.device):
                    adv_for_latent = _TVResize(full_size)(adv_full)
                    adv_for_latent = _TVResize(self.config.size)(adv_for_latent)
                else:
                    adv_for_latent = F.interpolate(adv_full, size=full_size, mode="bilinear", align_corners=False)
                    adv_for_latent = F.interpolate(
                        adv_for_latent, size=source.shape[-2:], mode="bilinear", align_corners=False
                    )
            adv_crops = torch.cat([self._crop(adv_for_latent, off) for off in offsets], dim=0)
            adv_lat = self._latent(adv_crops)

            # Norm in fp32: fp16 accumulation over 16k latent values overflows
            # even when every individual latent is finite.
            latent_loss = (adv_lat.float() - tgt.float()).flatten(1).norm(dim=1).mean()
            do_lpips = (i % max(1, cfg.lpips_every) == 0) or (i == cfg.steps - 1)
            lp_val = None
            if do_lpips:
                lp = self.lpips_fn(adv_full, base)
                if isinstance(lp, (tuple, list)):
                    lp = lp[0]
                lp_val = lp.float().mean()
                pen = torch.relu(lp.float() - budget).sum() * cfg.penalty
            else:
                pen = torch.zeros((), device=adv_full.device, dtype=adv_full.dtype)
            total = latent_loss + pen
            # TorchTPU is asynchronous; a host sync every step destroys the
            # pipeline.  Check every 25 steps (and always in debug mode).
            check_finite = (not is_tpu(self.device)) or (i % 25 == 0)
            finite = bool(torch.isfinite(total).all()) if check_finite else True
            if cfg.debug:
                if is_tpu(self.device):
                    # Do not call .item() on TPU: every host sync drains the
                    # async queue and makes the step loop look "turtle slow".
                    if i % 10 == 0 or i == cfg.steps - 1:
                        print(f"step {i:4d} (TPU: values omitted to avoid host sync)")
                else:
                    with torch.no_grad():
                        print(
                            f"step {i:4d} latent={latent_loss.item():.4f} "
                            f"lpips={(lp_val.item() if lp_val is not None else float('nan')):.4f} total={total.item():.4f} "
                            f"mod=[{modifier.min().item():.4f},{modifier.max().item():.4f}] "
                            f"finite={finite}"
                        )
            if not finite:
                raise RuntimeError("optimisation diverged (non-finite loss); try a lower lr")

            if adam is not None:
                adam.zero_grad(set_to_none=True)
                total.backward()
                adam.step()
                with torch.no_grad():
                    modifier.data.clamp_(
                        -budget * cfg.clamp_factor, budget * cfg.clamp_factor
                    )
            else:
                grad = torch.autograd.grad(total, modifier)[0]
                if (not is_tpu(self.device)) or (i % 25 == 0):
                    if not torch.isfinite(grad).all():
                        grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
                        if cfg.debug:
                            print(f"step {i:4d} WARNING: non-finite gradient was zeroed")
                with torch.no_grad():
                    modifier = (modifier - grad * step_size).clamp(
                        -budget * cfg.clamp_factor, budget * cfg.clamp_factor
                    )
                modifier.requires_grad_(True)

            if cfg.log_every and (i % cfg.log_every == 0 or i == cfg.steps - 1):
                print(f"step {i:4d}  latent={latent_loss.item():.4f}  lpips={lp.mean().item():.4f}")

            if on_step is not None and (i % max(1, cfg.steps // 8) == 0 or i == cfg.steps - 1):
                with torch.no_grad():
                    preview = torch.clamp(modifier.to(base.dtype) + base, -1, 1)
                on_step(i + 1, cfg.steps, preview)

        with torch.no_grad():
            out = torch.clamp(modifier.to(base.dtype) + base, -1, 1)
        if cfg.debug:
            print(
                f"final out=[{out.min().item():.4f},{out.max().item():.4f}] "
                f"finite={bool(torch.isfinite(out).all())}"
            )
        return out
