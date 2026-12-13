from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path

from cryptography.fernet import Fernet

from shadekit.targets import TargetTable


class TestBYOK(unittest.TestCase):
    def test_decrypt_full_asset_like_pickle(self):
        key = Fernet.generate_key()
        obj = {
            "target_concepts": ["cat", "dog"],
            "precompute_mapping": {"dog": "cat"},
            "target_concepts_embs": None,
        }
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "full_asset3.p"
            p.write_bytes(Fernet(key).encrypt(pickle.dumps(obj)))
            table = TargetTable.from_full_asset(p, key)
            self.assertEqual(table.concepts, ["cat", "dog"])
            self.assertEqual(table.lookup("dog"), "cat")


if __name__ == "__main__":
    unittest.main()
