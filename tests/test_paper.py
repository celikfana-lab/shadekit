from __future__ import annotations

import io
import tempfile
import unittest
from dataclasses import replace
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from shadekit.config import ShadeConfig
from shadekit.paper_batch import shade_paper_zip
from shadekit.paper_core import (
    PaperOptimizer,
    choose_paper_destination,
    paper_anchor_prompt,
    paper_square,
    select_paper_candidates,
)
from shadekit.pipeline import ShadePipeline


class FakeVAE:
    def __init__(self):
        self.p = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        return iter([self.p])

    def encode(self, x):
        mean = F.avg_pool2d(x, 8)
        return type("Out", (), {"latent_dist": type("D", (), {"mean": mean})()})()


class FakeLPIPS:
    def __call__(self, a, b):
        return (a - b).abs().mean().view(1, 1, 1, 1)


class FakePipe:
    device = "cpu"

    def __call__(self, **kwargs):
        size = kwargs.get("height", 64)
        return type("Out", (), {"images": [Image.new("RGB", (size, size), "blue")]})()


class FakeCLIP:
    def text_features(self, texts):
        table = {
            "cat": [1.0, 0.0],
            "dog": [0.0, 1.0],
            "cat portrait": [0.9, 0.1],
            "dog portrait": [0.1, 0.9],
            "cat sketch": [0.8, 0.2],
            "dog sketch": [0.2, 0.8],
        }
        return torch.tensor([table.get(t, [0.0, 1.0]) for t in texts], dtype=torch.float32)


class TestPaperCore(unittest.TestCase):
    def test_paper_preset_matches_paper(self):
        c = ShadeConfig.paper()
        self.assertTrue(c.paper)
        self.assertEqual((c.optimizer, c.steps, c.target_mode), ("adam", 500, "txt2img"))
        self.assertAlmostEqual(c.lpips_budget, 0.07)
        self.assertFalse(c.mask)
        self.assertEqual(c.paper_distance, "l2sq")
        self.assertFalse(c.resize_roundtrip)

    def test_square_crop_is_512(self):
        out = paper_square(Image.new("RGB", (1000, 600), "red"), 512)
        self.assertEqual(out.size, (512, 512))
        out = paper_square(Image.new("RGB", (300, 900), "red"), 512)
        self.assertEqual(out.size, (512, 512))

    def test_destination_same_category(self):
        for _ in range(10):
            self.assertNotEqual(choose_paper_destination("cat", seed=3), "cat")
        self.assertIn("painting", paper_anchor_prompt("anime", style=True).lower())
        self.assertEqual(paper_anchor_prompt("cat"), "a photo of cat")

    def test_clip_selection_samples_top_pool(self):
        images = [Image.new("RGB", (64, 64), c) for c in ("red", "green", "blue", "white")]
        texts = ["dog portrait", "cat portrait", "dog sketch", "cat sketch"]
        chosen = select_paper_candidates(
            images, texts, "cat", num=2, clip_adapter=FakeCLIP(), pool_size=2, seed=1
        )
        self.assertEqual(len(chosen), 2)
        self.assertEqual({c.text for c in chosen}, {"cat portrait", "cat sketch"})
        self.assertTrue(all(c.score > 0 for c in chosen))

    def test_optimizer_runs_without_pixel_clamp(self):
        cfg = replace(ShadeConfig.paper(), size=64, steps=2, lr=0.01, lpips_budget=0.07)
        opt = PaperOptimizer(FakeVAE(), FakeLPIPS(), cfg)
        src = torch.zeros(1, 3, 64, 64)
        anchor = torch.ones(1, 3, 64, 64)
        out = opt.optimize(src, anchor)
        self.assertEqual(tuple(out.shape), (1, 3, 64, 64))
        self.assertTrue(torch.isfinite(out).all())


class TestPaperPipeline(unittest.TestCase):
    def test_single_image_uses_paper_path(self):
        cfg = replace(ShadeConfig.paper(), size=64, steps=1, target_steps=1)
        app = ShadePipeline(FakePipe(), FakeVAE(), FakeLPIPS(), cfg)
        events = []
        res = app.shade_with_info(
            Image.new("RGB", (128, 96), "red"),
            target="dog",
            source_concept="cat",
            auto=False,
            visualize=True,
            progress=events.append,
        )
        self.assertEqual(res.target, "dog")
        self.assertEqual(tuple(res.image.size), (64, 64))
        self.assertIn("Poison image", " ".join(res.visuals))
        self.assertIn("target", [e["phase"] for e in events])
        self.assertEqual(events[-1]["phase"], "final")

    def test_full_dataset_pairs_each_image_with_anchor(self):
        cfg = replace(ShadeConfig.paper(), size=64, steps=1, target_steps=1, paper_n=2, paper_pool=3)
        app = ShadePipeline(FakePipe(), FakeVAE(), FakeLPIPS(), cfg)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "in.zip"
            with zipfile.ZipFile(src, "w") as z:
                for i, color in enumerate(("red", "green", "blue")):
                    buf = io.BytesIO()
                    Image.new("RGB", (96, 64), color).save(buf, format="PNG")
                    z.writestr(f"art-{i}.png", buf.getvalue())
            out = root / "out.zip"
            res = shade_paper_zip(
                app, src, out, source_concept="cat", target="dog", num=2, auto=False
            )
            self.assertEqual((res.processed, res.total), (2, 2))
            with zipfile.ZipFile(out) as z:
                names = z.namelist()
                self.assertEqual(len([n for n in names if n.startswith("poison/") and n.endswith(".png")]), 2)
                self.assertEqual(len([n for n in names if n.startswith("anchors/")]), 2)
                self.assertIn("paper-report.txt", names)


if __name__ == "__main__":
    unittest.main()
