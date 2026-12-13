from __future__ import annotations

import unittest
from types import SimpleNamespace

from PIL import Image
import torch

from shadekit.models import make_target


class FakePipe:
    device = "cpu"

    def __call__(self, **kwargs):
        return SimpleNamespace(images=[Image.new("RGB", (512, 512), (1, 2, 3))])


class FakeVAE:
    config = SimpleNamespace(scaling_factor=0.18215)

    def decode(self, latents):
        return SimpleNamespace(sample=torch.zeros(1, 3, 8, 8))


class CallbackPipe(FakePipe):
    vae = FakeVAE()

    def __call__(self, **kwargs):
        callback = kwargs.get("callback_on_step_end")
        if callback is not None:
            latents = torch.zeros(1, 4, 2, 2)
            for step in range(3):
                callback(self, step, None, {"latents": latents})
        return SimpleNamespace(images=[Image.new("RGB", (512, 512), (1, 2, 3))])


class TestTarget(unittest.TestCase):
    def test_txt2img_size(self):
        out = make_target(FakePipe(), "a photo of a cat", mode="txt2img")
        self.assertEqual(out.size, (512, 512))

    def test_img2img_restores_source_size(self):
        src = Image.new("RGB", (600, 400))
        out = make_target(FakePipe(), "a photo of a cat", source=src, mode="img2img")
        self.assertEqual(out.size, (600, 400))

    def test_diffusion_progress_callback(self):
        events = []
        make_target(
            CallbackPipe(), "a photo of a cat", mode="txt2img", steps=3,
            on_diffusion_step=lambda step, total, image: events.append((step, total, image.size)),
        )
        self.assertEqual(events, [(1, 3, (8, 8)), (2, 3, (8, 8)), (3, 3, (8, 8))])

    def test_img2img_requires_source(self):
        with self.assertRaises(ValueError):
            make_target(FakePipe(), "a photo of a cat", mode="img2img")


if __name__ == "__main__":
    unittest.main()
