from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from shadekit.metadata import alt_text_for, load_rgb_with_exif, save_protected
from shadekit.targets import TargetTable
from shadekit.concepts import choose_target


class TestMetadata(unittest.TestCase):
    def test_exif_and_alt_sidecar(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "in.png"
            exif = Image.Exif()
            exif[315] = "test artist"
            Image.new("RGB", (16, 16), (1, 2, 3)).save(src, exif=exif)

            img, exif_bytes = load_rgb_with_exif(str(src))
            out = Path(d) / "out.png"
            save_protected(img, str(out), exif=exif_bytes, alt_text="dog")

            with Image.open(out) as check:
                self.assertEqual(check.getexif().get(315), "test artist")
            self.assertEqual(Path(str(out) + ".txt").read_text().strip(), "dog")

    def test_target_table_mapping_wins(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "table.json"
            p.write_text('{"target_concepts": ["cat", "dog"], "precompute_mapping": {"dog": "cat"}}')
            table = TargetTable.from_json(p)
            self.assertEqual(choose_target("dog", ["cat"], None, None, table=table), "cat")
            self.assertEqual(alt_text_for("dog"), "dog")


if __name__ == "__main__":
    unittest.main()
