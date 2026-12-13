from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from PIL import Image

from shadekit.config import ShadeConfig
from shadekit.glaze_core import GlazeAppOptimizer
from shadekit.pipeline import ShadePipeline


class FakeVAE:
    def __init__(self):
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.calls = 0

    def parameters(self):
        return iter([self.p])

    def encode(self, x):
        self.calls += 1
        mean = F.avg_pool2d(x, 8)
        return type("Out", (), {"latent_dist": type("D", (), {"mean": mean})()})()

    def decode(self, z):
        return type("Out", (), {"sample": F.interpolate(z, scale_factor=8, mode="nearest")})()


class FakeScheduler:
    class Config:
        num_train_timesteps = 1000
    config = Config()

    def add_noise(self, latent, noise, t):
        return latent + noise * 0.1


class FakeLPIPS:
    def __call__(self, a, b):
        return (a - b).abs().mean().view(1, 1, 1, 1)


class FakePipe:
    device = "cpu"

    def __call__(self, **kwargs):
        size = kwargs.get("image").size if kwargs.get("image") is not None else (64, 64)
        if hasattr(size, "size"):
            size = size.size
        return type("Out", (), {"images": [Image.new("RGB", size, "blue")]})()


class TestGlazeAppOptimizer(unittest.TestCase):
    def test_shape_and_budget(self):
        cfg = ShadeConfig(family="glaze", glaze_mode="app", steps=2, lr=0.01,
                          lpips_budget=0.02, eot=1, size=512, seed=1)
        opt = GlazeAppOptimizer(FakeVAE(), FakeScheduler(), FakeLPIPS(), cfg)
        src = torch.zeros(1, 3, 512, 512)
        out = opt.optimize(src)
        self.assertEqual(tuple(out.shape), (1, 3, 512, 512))
        self.assertTrue(torch.isfinite(out).all())
        self.assertLessEqual((out - src).abs().max().item(), 0.02 + 1e-4)

    def test_pipeline_app_needs_no_target(self):
        cfg = ShadeConfig(family="glaze", glaze_mode="app", steps=1, lr=0.01,
                          lpips_budget=0.02, eot=1, size=64, seed=1)
        app = ShadePipeline(None, FakeVAE(), FakeLPIPS(), cfg, scheduler=FakeScheduler())
        events = []
        res = app.shade_with_info(Image.new("RGB", (64, 64), "red"), target=None, auto=True, visualize=True, progress=events.append)
        self.assertEqual(tuple(res.image.size), (64, 64))
        self.assertIn("untargeted", res.target)
        self.assertIsNone(res.concept)
        self.assertIn("Perturbation", " ".join(res.visuals))
        self.assertEqual(len(res.visuals), 3)
        self.assertEqual(events[0]["phase"], "status")
        self.assertEqual(events[-1]["phase"], "final")
        self.assertIn("step", [e["phase"] for e in events])
        self.assertTrue(any("noise_image" in e for e in events))
        self.assertTrue(any("noise_stats" in e for e in events))

    def test_pipeline_research_uses_style_target(self):
        cfg = ShadeConfig(family="glaze", glaze_mode="research", steps=1, lr=0.01,
                          lpips_budget=0.05, eot=1, size=64, seed=1)
        app = ShadePipeline(FakePipe(), FakeVAE(), FakeLPIPS(), cfg, img2img=FakePipe())
        events = []
        res = app.shade_with_info(
            Image.new("RGB", (64, 64), "red"),
            target="an oil painting by Van Gogh",
            auto=False,
            visualize=True,
            progress=events.append,
        )
        self.assertEqual(tuple(res.image.size), (64, 64))
        self.assertIn("Van Gogh", res.target)
        self.assertIsNone(res.concept)
        self.assertIn("Style target", " ".join(res.visuals))
        self.assertEqual(len(res.visuals), 4)
        self.assertIn("target", [e["phase"] for e in events])
        self.assertEqual(events[-1]["phase"], "final")


if __name__ == "__main__":
    unittest.main()
