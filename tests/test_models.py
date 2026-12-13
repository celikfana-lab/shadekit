from __future__ import annotations

import unittest
from types import SimpleNamespace

from PIL import Image

from shadekit.models import make_target


class FakePipe:
    device = "cpu"

    def __call__(self, **kwargs):
        return SimpleNamespace(images=[Image.new("RGB", (512, 512), (1, 2, 3))])


class TestTarget(unittest.TestCase):
    def test_txt2img_size(self):
        out = make_target(FakePipe(), "a photo of a cat", mode="txt2img")
        self.assertEqual(out.size, (512, 512))

    def test_img2img_restores_source_size(self):
        src = Image.new("RGB", (600, 400))
        out = make_target(FakePipe(), "a photo of a cat", source=src, mode="img2img")
        self.assertEqual(out.size, (600, 400))

    def test_img2img_requires_source(self):
        with self.assertRaises(ValueError):
            make_target(FakePipe(), "a photo of a cat", mode="img2img")


if __name__ == "__main__":
    unittest.main()
