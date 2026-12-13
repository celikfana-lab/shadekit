from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path

from shadekit.assets import AssetStore


class TestAssets(unittest.TestCase):
    def test_install_zip_keeps_known_assets_only(self):
        with tempfile.TemporaryDirectory() as d:
            z = Path(d) / "bundle.zip"
            with zipfile.ZipFile(z, "w") as zf:
                zf.writestr("full_asset3.p", b"not-the-real-asset")
                zf.writestr("base/base/model_index.json", "{}")
                zf.writestr("Nightshade.exe", b"MZ")
                zf.writestr("_internal/python311.dll", b"MZ")
            store = AssetStore(Path(d) / "out")
            paths = store.install_zip(z, verify=False)
            names = {str(p.relative_to(store.root)) for p in paths}
            self.assertIn("full_asset3.p", names)
            self.assertIn("base/base/model_index.json", names)
            self.assertNotIn("Nightshade.exe", names)
            self.assertFalse(any("python311.dll" in n for n in names))


if __name__ == "__main__":
    unittest.main()
