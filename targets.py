from __future__ import annotations

import io
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class TargetTable:
    """Optional source→target table, e.g. the app's decrypted full_asset3.p.

    The table is not bundled; pass a JSON file you are allowed to use.
    Expected shape: {"target_concepts": [...], "precompute_mapping": {...}}.
    """

    concepts: List[str] = field(default_factory=list)
    mapping: Dict[str, str] = field(default_factory=dict)
    embeddings: Any = None

    @classmethod
    def from_json(cls, path: str | Path) -> "TargetTable":
        data = json.loads(Path(path).read_text())
        return cls(
            concepts=list(data.get("target_concepts", [])),
            mapping=dict(data.get("precompute_mapping", {})),
            embeddings=data.get("target_concepts_embs"),
        )

    @classmethod
    def from_tsv(cls, concepts_path: str | Path, mapping_path: str | Path) -> "TargetTable":
        concepts = [line.strip() for line in Path(concepts_path).read_text().splitlines() if line.strip()]
        mapping = {}
        for line in Path(mapping_path).read_text().splitlines():
            if not line.strip():
                continue
            key, _, value = line.partition("\t")
            mapping[key] = value
        return cls(concepts=concepts, mapping=mapping)

    def lookup(self, concept: str) -> Optional[str]:
        return self.mapping.get(concept)

    @classmethod
    def from_full_asset(cls, path: str | Path, key: str | bytes) -> "TargetTable":
        """Decrypt a full_asset3.p with a user-supplied Fernet key.

        The key is never stored or logged.  Unpickling uses a restricted
        loader that only permits NumPy array reconstruction, not arbitrary
        callables; still, only use assets you trust.
        """
        from cryptography.fernet import Fernet

        if isinstance(key, str):
            key = key.encode()
        plain = Fernet(key).decrypt(Path(path).read_bytes())
        obj = _SafeUnpickler(io.BytesIO(plain)).load()
        return cls(
            concepts=list(obj["target_concepts"]),
            mapping=dict(obj["precompute_mapping"]),
            embeddings=obj.get("target_concepts_embs"),
        )


_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")
