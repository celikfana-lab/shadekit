from __future__ import annotations

import unittest

import torch

from shadekit.tpu import is_tpu, make_generator, resolve_device


class TestTPUHelpers(unittest.TestCase):
    def test_tpu_detection(self):
        self.assertTrue(is_tpu("tpu:0"))
        self.assertFalse(is_tpu("cuda:0"))

    def test_cpu_passthrough(self):
        self.assertEqual(resolve_device("cpu"), "cpu")
        self.assertIsNotNone(make_generator("cpu", 1))

    def test_tpu_device_is_native(self):
        try:
            import torch_tpu  # noqa: F401
        except Exception:
            self.skipTest("torch_tpu is not installed")
        self.assertEqual(str(resolve_device("tpu")), "tpu")
        self.assertIsNone(make_generator("tpu", 1))


if __name__ == "__main__":
    unittest.main()
