from __future__ import annotations

import unittest

from shadekit.app_presets import app_config, paper_config


class TestPresets(unittest.TestCase):
    def test_default_gui_state(self):
        c = app_config("DEFAULT", 0)
        self.assertEqual((c.steps, c.eot, c.penalty), (100, 1, 1000))
        self.assertAlmostEqual(c.lpips_budget, 0.07)
        self.assertAlmostEqual(c.lr, 0.1)

    def test_low_and_render_quality(self):
        c = app_config("LOW", 3)
        self.assertEqual((c.steps, c.eot, c.penalty), (500, 6, 800))
        self.assertAlmostEqual(c.lpips_budget, 0.035)
        self.assertAlmostEqual(c.lr, 0.03)

    def test_paper_mode(self):
        c = paper_config()
        self.assertEqual((c.steps, c.optimizer, c.target_mode, c.mask), (500, "adam", "txt2img", False))
        self.assertEqual(c.target_steps, 50)

    def test_high_adds_200_steps(self):
        c = app_config("HIGH", 0)
        self.assertEqual(c.steps, 300)
        self.assertAlmostEqual(c.lpips_budget, 0.12)
        self.assertAlmostEqual(c.lr, 0.2)


if __name__ == "__main__":
    unittest.main()
