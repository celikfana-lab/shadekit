from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F
from PIL import Image

from shadekit.config import ShadeConfig
from shadekit.core import (
    LatentOptimizer,
    apply_target_mask,
    composite_full_resolution,
    fit_short_side,
    image_to_tensor,
    tensor_to_image,
)


class FakeVAE:
    def __init__(self):
        self.calls = 0

    def encode(self, x):
        self.calls += 1
        mean = F.avg_pool2d(x, 8)
        return type("Out", (), {"latent_dist": type("D", (), {"mean": mean})()})()


class BigVAE(FakeVAE):
    """Latents large enough that an fp16 norm would overflow."""

    def encode(self, x):
        mean = super().encode(x).latent_dist.mean * 1000.0
        return type("Out", (), {"latent_dist": type("D", (), {"mean": mean})()})()


class FakeLPIPS:
    def __init__(self):
        self.calls = 0

    def __call__(self, a, b):
        self.calls += 1
        return (a - b).abs().mean().view(1, 1, 1, 1)


class TestOptimizer(unittest.TestCase):
    def test_square_caches_target(self):
        vae = FakeVAE()
        cfg = ShadeConfig(steps=3, eot=4)
        opt = LatentOptimizer(vae, FakeLPIPS(), cfg)
        src = torch.randn(1, 3, 512, 512)
        tgt = torch.randn(1, 3, 512, 512)
        out = opt.optimize(src, tgt)
        self.assertEqual(tuple(out.shape), (1, 3, 512, 512))
        # 1 target encode + one adversarial encode per step (eot forced to 1)
        self.assertEqual(vae.calls, 1 + 3)

    def test_adam_half_input_is_finite(self):
        vae = FakeVAE()
        cfg = ShadeConfig(steps=2, optimizer="adam")
        opt = LatentOptimizer(vae, FakeLPIPS(), cfg)
        src = torch.randn(1, 3, 512, 512).half()
        tgt = torch.randn(1, 3, 512, 512).half()
        out = opt.optimize(src, tgt)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(out.dtype, torch.float16)

    def test_adam_runs(self):
        vae = FakeVAE()
        cfg = ShadeConfig(steps=2, optimizer="adam")
        opt = LatentOptimizer(vae, FakeLPIPS(), cfg)
        src = torch.randn(1, 3, 512, 512)
        tgt = torch.randn(1, 3, 512, 512)
        out = opt.optimize(src, tgt)
        self.assertEqual(tuple(out.shape), (1, 3, 512, 512))
        self.assertEqual(vae.calls, 1 + 2)

    def test_fp16_norm_does_not_overflow(self):
        cfg = ShadeConfig(steps=1, optimizer="pgd", lr=0.1)
        opt = LatentOptimizer(BigVAE(), FakeLPIPS(), cfg)
        src = torch.zeros(1, 3, 512, 512).half()
        tgt = torch.ones(1, 3, 512, 512).half()
        out = opt.optimize(src, tgt)
        self.assertTrue(torch.isfinite(out).all())

    def test_lpips_interval(self):
        vae = FakeVAE()
        lp = FakeLPIPS()
        cfg = ShadeConfig(steps=4, lpips_every=2)
        opt = LatentOptimizer(vae, lp, cfg)
        src = torch.randn(1, 3, 512, 512)
        tgt = torch.randn(1, 3, 512, 512)
        opt.optimize(src, tgt)
        # steps 0, 2 and the final step 3
        self.assertEqual(lp.calls, 3)

    def test_nonsquare_batches_eot_and_caches(self):
        vae = FakeVAE()
        cfg = ShadeConfig(steps=2, eot=2)
        opt = LatentOptimizer(vae, FakeLPIPS(), cfg)
        src = torch.randn(1, 3, 512, 768)
        tgt = torch.randn(1, 3, 512, 768)
        out = opt.optimize(src, tgt)
        self.assertEqual(tuple(out.shape), (1, 3, 512, 768))
        # target latents are cached per sampled offset; at most eot*steps
        # unique target offsets plus one adversarial encode per step.
        self.assertLessEqual(vae.calls, 2 * 2 + 2)


class TestCache(unittest.TestCase):
    def test_target_latent_is_cached(self):
        vae = FakeVAE()
        opt = LatentOptimizer(vae, FakeLPIPS(), ShadeConfig())
        tgt = torch.randn(1, 3, 512, 512)
        opt._setup_geometry(tgt)
        a = opt._target_latent(tgt, 0)
        b = opt._target_latent(tgt, 0)
        self.assertIs(a, b)
        self.assertEqual(vae.calls, 1)


class TestMask(unittest.TestCase):
    def test_full_change_falls_back_to_full_mask(self):
        src = torch.zeros(1, 3, 8, 8)
        tgt = torch.ones(1, 3, 8, 8)
        masked = apply_target_mask(src, tgt, ShadeConfig())
        self.assertTrue(torch.equal(masked, tgt))

    def test_tiny_change_falls_back_to_full_mask(self):
        src = torch.zeros(1, 3, 8, 8)
        tgt = src + 0.01
        masked = apply_target_mask(src, tgt, ShadeConfig())
        self.assertTrue(torch.equal(masked, tgt))

    def test_partial_change_is_masked(self):
        src = torch.zeros(1, 3, 8, 8)
        tgt = torch.zeros(1, 3, 8, 8)
        tgt[:, :, 0:2, 0:2] = 1.0
        masked = apply_target_mask(src, tgt, ShadeConfig())
        self.assertTrue(torch.equal(masked[:, :, 0:2, 0:2], tgt[:, :, 0:2, 0:2]))
        self.assertTrue(torch.equal(masked[:, :, 4:, 4:], src[:, :, 4:, 4:]))


class TestImageIO(unittest.TestCase):
    def test_fit_short_side(self):
        img = Image.new("RGB", (1000, 500))
        out = fit_short_side(img, 512)
        self.assertEqual(out.size, (1024, 512))

    def test_composite(self):
        full = Image.new("RGB", (800, 600), (100, 100, 100))
        src = torch.zeros(1, 3, 512, 512)
        adv = torch.full((1, 3, 512, 512), 0.1)
        out = composite_full_resolution(full, src, adv)
        self.assertEqual(out.size, (800, 600))
        self.assertNotEqual(out.getpixel((0, 0)), (100, 100, 100))

    def test_roundtrip(self):
        img = Image.new("RGB", (32, 32), (10, 20, 30))
        t = image_to_tensor(img)
        back = tensor_to_image(t)
        self.assertEqual(back.size, (32, 32))


if __name__ == "__main__":
    unittest.main()
