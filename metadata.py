from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps


def load_rgb_with_exif(path: str) -> tuple[Image.Image, Optional[bytes]]:
    """Load RGB, apply EXIF orientation, return bytes safe to write back."""
    src = Image.open(path)
    exif = src.getexif()
    if 274 in exif:  # Orientation
        exif[274] = 1
    exif_bytes = exif.tobytes() if len(exif) else None
    img = ImageOps.exif_transpose(src).convert("RGB")
    return img, exif_bytes


def save_protected(
    image: Image.Image,
    path: str,
    exif: Optional[bytes] = None,
    alt_text: Optional[str] = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {}
    if exif:
        kwargs["exif"] = exif
    if out.suffix.lower() in {".jpg", ".jpeg"}:
        kwargs.setdefault("quality", 100)
    image.save(out, **kwargs)
    if alt_text:
        out.with_suffix(out.suffix + ".txt").write_text(alt_text + "\n")
    return out


def alt_text_for(concept: str, target: str | None = None) -> str:
    # The app's result file associates the output with the source concept.
    return concept or (target or "")
