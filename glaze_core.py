from __future__ import annotations

import random
from typing import Callable, Optional, Tuple

import torch
import torch.nn.functional as F

from .config import ShadeConfig
from .tpu import is_tpu, make_generator


class GlazeAppOptimizer:
    """Reverse-engineered Glaze 2.2 application optimiser.

    The shipped app is *untargeted*.  For each crop it encodes the source and
    the adversarial image, adds DDPM noise at timestep 50, decodes both back to
    image space, and maximises the distance between the two decoded results.
    The only constraint is an LPIPS penalty.  The update is sign-PGD.
    """

    def __init__(self, vae, scheduler, lpips_fn, config: ShadeConfig):
        self.vae = vae
        self.scheduler = scheduler
        self.lpips_fn = lpips_fn
        self.config = config
        self.device = str(next(vae.parameters()).device)
        self.dtype = next(vae.parameters()).dtype
        self.eot_size = config.glaze_eot_size
        if self.device == "cpu":
            self.eot_size = 256
        elif self.device.startswith("cuda") and torch.cuda.is_available():
            total_mb = torch.cuda.get_device_properties(0).total_memory / 1048576
            if total_mb < 6500:
                self.eot_size = 256

    # -- geometry -----------------------------------------------------------

    def _crop(self, x: torch.Tensor, i: int, j: int, square: int, long_width: bool) -> torch.Tensor:
        if long_width:
            return x[..., j:j + square, i:i + square]
        return x[..., i:i + square, j:j + square]

    def _geometry(self, source: torch.Tensor) -> tuple[int, int, int, bool, int]:
        size = self.config.size
        square = min(self.eot_size, size)
        h, w = source.shape[-2], source.shape[-1]
        eot = max(1, self.config.eot)
        if square < size - 10:
            eot *= 2
        if h == size and w == size:
            r_range = c_range = 0
            long_width = False
            eot = 1 if square == size else 4
        elif w > size and h == size:
            r_range = w - square
            c_range = size - square
            long_width = True
        elif h > size and w == size:
            r_range = h - square
            c_range = size - square
            long_width = False
        else:
            raise ValueError(f"expected one side {size}, got {h}x{w}")
        return r_range, c_range, eot, long_width, square

    def _offsets(self, r_range: int, c_range: int, eot: int, square: int, size: int) -> list[tuple[int, int]]:
        if size == square:
            return [(0, 0)] * eot
        if r_range == 0 and c_range == 0:
            corners = [(0, 0), (square, square), (0, square), (square, 0)]
            return corners[:eot]
        return [
            (random.randrange(r_range) if r_range else 0,
             random.randrange(c_range) if c_range else 0)
            for _ in range(eot)
        ]

    # -- feature round-trip -------------------------------------------------

    def _roundtrip(self, x: torch.Tensor, crop_i: int, crop_j: int, long_width: bool,
                   square: int, seed: int, no_grad: bool) -> torch.Tensor:
        cfg = self.config
        gen = make_generator(x.device, int(seed))
        # The app adds pixel noise to the crop input as an augmentation.
        if cfg.lpips_budget:
            x = x + torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype) * (cfg.lpips_budget / 3.0)
        crop = self._crop(x, crop_i, crop_j, square, long_width)
        ctx = torch.no_grad() if no_grad else torch.enable_grad()
        with ctx:
            latent = self.vae.encode(crop).latent_dist.mean
            latent = latent * 0.18215
            noise = torch.randn(latent.shape, generator=gen, device=latent.device, dtype=latent.dtype)
            t = torch.tensor([cfg.glaze_noise_timestep], device=latent.device, dtype=torch.long)
            noisy = self.scheduler.add_noise(latent, noise, t).to(latent.dtype)
            dec = self.vae.decode(noisy / 0.18215).sample
            return torch.clamp(dec, -1.0, 1.0)

    # -- main loop ----------------------------------------------------------

    def optimize(self, source: torch.Tensor, full_size: Optional[Tuple[int, int]] = None,
                 on_step: Optional[Callable] = None) -> torch.Tensor:
        cfg = self.config
        r_range, c_range, eot, long_width, square = self._geometry(source)
        gen = make_generator(source.device, int(cfg.seed or 0))
        # Float32 master: fp16 decoded-image norms can overflow even when the
        # VAE forward pass itself is finite.
        modifier = torch.randn(source.shape, generator=gen, device=source.device, dtype=torch.float32) * cfg.glaze_init_scale
        modifier.requires_grad_(True)

        for step in range(cfg.steps):
            step_size = cfg.lr - (cfg.lr - cfg.lr / 100.0) / cfg.steps * step
            offsets = self._offsets(r_range, c_range, eot, square, cfg.size)
            grad_sum = torch.zeros_like(modifier)
            for crop_i, crop_j in offsets:
                seed = random.randrange(0, 10000)
                src_rt = self._roundtrip(source, crop_i, crop_j, long_width, square, seed, no_grad=True)
                adv_full = torch.clamp(modifier.to(source.dtype) + source, -1.0, 1.0)
                adv_in = adv_full
                if full_size is not None:
                    adv_in = F.interpolate(adv_in, size=full_size, mode="bilinear", align_corners=False)
                    adv_in = F.interpolate(adv_in, size=source.shape[-2:], mode="bilinear", align_corners=False)
                adv_rt = self._roundtrip(adv_in, crop_i, crop_j, long_width, square, seed, no_grad=False)
                loss = -(adv_rt.float() - src_rt.float()).flatten(1).norm(dim=1).mean()
                grad_sum = grad_sum + torch.autograd.grad(loss, modifier)[0].detach()
            grad_sum = grad_sum / max(1, eot)

            adv_full = torch.clamp(modifier.to(source.dtype) + source, -1.0, 1.0)
            lp = self.lpips_fn(adv_full, source)
            if isinstance(lp, (tuple, list)):
                lp = lp[0]
            lp = lp.float().mean()
            pen = torch.relu(lp - cfg.lpips_budget) * cfg.glaze_lpips_grad_scale
            lp_grad = torch.autograd.grad(pen, modifier)[0]
            lp_grad = torch.nan_to_num(lp_grad, nan=0.0, posinf=0.0, neginf=0.0)
            lp_grad = torch.clamp(lp_grad, -cfg.glaze_lpips_grad_clip, cfg.glaze_lpips_grad_clip)
            total_grad = grad_sum + lp_grad.detach()

            if (not is_tpu(self.device)) or (step % 25 == 0):
                if not torch.isfinite(total_grad).all():
                    raise RuntimeError("Glaze optimisation diverged (non-finite gradient); try a lower lr")
            with torch.no_grad():
                modifier = (modifier - torch.sign(total_grad) * step_size).clamp(
                    -cfg.lpips_budget,
                    cfg.lpips_budget,
                )
            modifier.requires_grad_(True)

            if on_step is not None and (step % max(1, cfg.steps // 8) == 0 or step == cfg.steps - 1):
                with torch.no_grad():
                    preview = torch.clamp(modifier.to(source.dtype) + source, -1.0, 1.0)
                on_step(step + 1, cfg.steps, preview)

            if cfg.debug and (step % max(1, cfg.log_every or 1) == 0 or step == cfg.steps - 1):
                if is_tpu(self.device):
                    print(f"glaze-app step {step:4d} (TPU: values omitted to avoid host sync)")
                else:
                    print(
                        f"glaze-app step {step:4d} lpips={lp.item():.4f} "
                        f"budget={cfg.lpips_budget:.4f} mod=[{modifier.min().item():.4f},{modifier.max().item():.4f}]"
                    )

        with torch.no_grad():
            out = torch.clamp(modifier.to(source.dtype) + source, -1.0, 1.0)
        return out
