from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath
from typing import Iterable
from urllib.parse import urlparse

import requests

# MD5s from the app's downloader, used only to warn on mismatches.
KNOWN_MD5 = {
    "base.zip": "0404aa8a44342abb4de336aafa4878e6",
    "clip_model.p": "41c6e336016333b6210b9840d1283d9f",
    "lpips_fn.p": "8f620cf22264148cd1469f9ce42d7afb",
    "full_asset3.p": "1547fd0ff3c7197b864ba09172c85da7",
    "blip_model.pt": "724ff7827b5360829485f823a6a92524",
    "blip_preprocessor2.pt": "111658da72192787d634a5845f9e0059",
    "bpe_simple_vocab_16e6.txt.gz": "933b7abbbbde62c36f02f0e6ccde464f",
}
ASSET_NAMES = set(KNOWN_MD5)
SKIP_DIRS = {"_internal", "Nightshade", "Nightshade-1.1-Windows", "__MACOSX"}


def md5(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _safe_join(root: Path, rel: PurePosixPath) -> Path:
    dest = (root / rel).resolve()
    if not str(dest).startswith(str(root.resolve()) + "/") and dest != root.resolve():
        raise ValueError(f"path escapes destination: {rel}")
    return dest


class AssetStore:
    """A local directory of model assets.

    Two ways to populate it:

    * ``install_zip``: take a ZIP you already have and copy only the known
      model files/directories out of it.  No executables or DLLs are copied.
    * ``download_manifest``: fetch a user-supplied JSON manifest over HTTPS.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def install_zip(self, zip_path: str | Path, verify: bool = True) -> list[Path]:
        installed: list[Path] = []
        with zipfile.ZipFile(zip_path) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                rel = PurePosixPath(info.filename)
                parts = [p for p in rel.parts if p not in SKIP_DIRS and p not in ("", ".")]
                if not parts:
                    continue
                rel = PurePosixPath(*parts)
                name = rel.name
                keep = name in ASSET_NAMES or "base" in rel.parts
                if not keep:
                    continue
                dest = _safe_join(self.root, rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out)
                if verify and name in KNOWN_MD5:
                    got = md5(dest)
                    if got != KNOWN_MD5[name]:
                        print(f"warning: {name} md5 {got} != expected {KNOWN_MD5[name]}")
                installed.append(dest)

        self._extract_base(installed)
        return installed

    def _extract_base(self, installed: list[Path] | None = None) -> None:
        base_zip = self.root / "base.zip"
        if not base_zip.exists() or (self.root / "base" / "base" / "model_index.json").exists():
            return
        # base.zip contains a top-level base/ directory; extracting into
        # <root>/base yields the app's <root>/base/base/... layout.
        with zipfile.ZipFile(base_zip) as zf:
            zf.extractall(self.root / "base")
        if installed is not None:
            installed.append(self.root / "base" / "base")

    def download_manifest(self, manifest_path: str | Path, allow_http: bool = False) -> list[Path]:
        data = json.loads(Path(manifest_path).read_text())
        entries = data.get("files", data) if isinstance(data, dict) else data
        out_paths: list[Path] = []
        for entry in entries:
            url = entry["url"]
            rel = PurePosixPath(entry.get("path") or Path(urlparse(url).path).name)
            dest = _safe_join(self.root, rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not allow_http and urlparse(url).scheme != "https":
                raise ValueError(f"refusing non-HTTPS URL: {url}")
            if dest.exists():
                ok = True
                if entry.get("md5") and md5(dest) != entry["md5"]:
                    ok = False
                if entry.get("sha256"):
                    h = hashlib.sha256(dest.read_bytes()).hexdigest()
                    ok = ok and h == entry["sha256"]
                if ok:
                    out_paths.append(dest)
                    continue
            tmp = dest.with_suffix(dest.suffix + ".part")
            with requests.get(url, stream=True, timeout=120, allow_redirects=True) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            if entry.get("md5") and md5(tmp) != entry["md5"]:
                tmp.unlink(missing_ok=True)
                raise ValueError(f"md5 mismatch for {url}")
            tmp.replace(dest)
            out_paths.append(dest)
        self._extract_base()
        return out_paths

    def list(self) -> list[tuple[str, int]]:
        out = []
        for p in sorted(self.root.rglob("*")):
            if p.is_file():
                out.append((str(p.relative_to(self.root)), p.stat().st_size))
        return out
