from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from shadekit.batch import shade_zip


class FakePipeline:
    def shade_file(self, inp, out, target=None, auto=True):
        Image.open(inp).save(out)
        Path(str(out) + ".txt").write_text("fake alt\n")
        return SimpleNamespace(concept="fake", target="target", alt_text="fake alt")


class TestBatch(unittest.TestCase):
    def test_zip_roundtrip_and_progress(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "in.zip"
            with zipfile.ZipFile(src, "w") as z:
                for name in ("a.png", "sub/b.png"):
                    from io import BytesIO
                    buf = BytesIO()
                    Image.new("RGB", (8, 8), (1, 2, 3)).save(buf, format="PNG")
                    z.writestr(name, buf.getvalue())
                z.writestr("notes.txt", "ignore me")
            calls = []
            out = Path(d) / "out.zip"
            res = shade_zip(
                FakePipeline(), src, out, target="cat", auto=False,
                progress=lambda i, t, n, s: calls.append((i, t)),
            )
            self.assertEqual((res.total, res.processed, res.failed), (2, 2, []))
            self.assertEqual(calls[0], (0, 2))
            with zipfile.ZipFile(out) as z:
                names = set(z.namelist())
                self.assertIn("protected/a.png", names)
                self.assertIn("protected/sub/b.png", names)
                self.assertIn("protected/a.png.txt", names)
                self.assertIn("shadekit-report.txt", names)
                self.assertNotIn("protected/notes.txt", names)


if __name__ == "__main__":
    unittest.main()
