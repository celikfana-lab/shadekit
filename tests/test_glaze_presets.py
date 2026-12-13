from __future__ import annotations

import unittest

from shadekit.config import ShadeConfig
from shadekit.glaze_presets import glaze_app_config, glaze_research_config


class TestGlazePresets(unittest.TestCase):
    def test_default_gui_state_is_150_steps(self):
        c = glaze_app_config("DEFAULT", 1)
        self.assertEqual((c.family, c.glaze_mode, c.steps, c.eot), ("glaze", "app", 150, 1))
        self.assertAlmostEqual(c.lpips_budget, 0.022)
        self.assertAlmostEqual(c.lr, 0.01)
        self.assertFalse(c.mask)
        self.assertEqual(c.target_mode, "none")

    def test_high_adds_50_steps(self):
        c = glaze_app_config("HIGH", 0)
        self.assertEqual(c.steps, 130)
        self.assertAlmostEqual(c.lpips_budget, 0.07)
        self.assertAlmostEqual(c.lr, 0.03)

    def test_research_targeted(self):
        c = glaze_research_config()
        self.assertEqual((c.family, c.glaze_mode, c.optimizer, c.steps), ("glaze", "research", "adam", 500))
        self.assertAlmostEqual(c.lpips_budget, 0.05)
        self.assertFalse(c.mask)
        self.assertEqual(c.target_mode, "img2img")

    def test_classmethods(self):
        self.assertEqual(ShadeConfig.glaze_app().glaze_mode, "app")
        self.assertEqual(ShadeConfig.glaze_research().glaze_mode, "research")


if __name__ == "__main__":
    unittest.main()
