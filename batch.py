from __future__ import annotations

import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable, Optional

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class BatchResult:
    zip_path: Path
    total: int
    processed: int
    failed: list[tuple[str, str]] = field(default_factory=list)
    seconds: float = 0.0
    report: str = ""


def _safe_rel(name: str) -> Optional[PurePosixPath]:
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts:
        return None
    return p


def shade_zip(
    pipeline,
    zip_path: str | Path,
    out_path: str | Path,
    target: str | None = None,
    auto: bool = True,
    progress: Callable[[int, int, str, float], None] | None = None,
) -> BatchResult:
    """Process every image in a ZIP and return a new ZIP.

    Output layout:
      protected/<original path>
      protected/<original path>.txt   (ALT tag)
      shadekit-report.txt

    Non-image members are ignored.  Path traversal is rejected.
    """
    src = Path(zip_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    failed: list[tuple[str, str]] = []

    with zipfile.ZipFile(src) as zin:
        members = [
            m for m in zin.infolist()
            if not m.is_dir()
            and Path(m.filename).suffix.lower() in IMAGE_SUFFIXES
            and _safe_rel(m.filename) is not None
        ]
        total = len(members)
        report = [f"shadekit batch: {src.name}", f"images: {total}", ""]
        processed = 0
        if progress:
            progress(0, total, "", 0.0)

        with tempfile.TemporaryDirectory(prefix="shadekit-batch-") as td, zipfile.ZipFile(
            out, "w", compression=zipfile.ZIP_DEFLATED
        ) as zout:
            tmp = Path(td)
            for idx, member in enumerate(members, 1):
                rel = _safe_rel(member.filename)
                if rel is None:
                    continue
                name = str(rel)
                try:
                    data = zin.read(member)
                    inp = tmp / f"in-{idx}{rel.suffix.lower()}"
                    dst = tmp / f"out-{idx}.png"
                    inp.write_bytes(data)
                    res = pipeline.shade_file(
                        str(inp),
                        str(dst),
                        target=target,
                        auto=auto,
                    )
                    zout.write(dst, f"protected/{name}")
                    side = Path(str(dst) + ".txt")
                    if side.exists():
                        zout.writestr(f"protected/{name}.txt", side.read_text())
                    report.append(f"OK\t{name}\t{res.concept}\t{res.target}\t{res.alt_text}")
                    processed += 1
                except Exception as exc:  # noqa: BLE001 - per-image failure
                    failed.append((name, str(exc)))
                    report.append(f"FAIL\t{name}\t{exc}")
                if progress:
                    progress(idx, total, name, time.time() - started)

            report.append("")
            report.append(f"processed: {processed}/{total}")
            if failed:
                report.append(f"failed: {len(failed)}")
            zout.writestr("shadekit-report.txt", "\n".join(report) + "\n")

    return BatchResult(
        zip_path=out,
        total=total,
        processed=processed,
        failed=failed,
        seconds=time.time() - started,
        report="\n".join(report),
    )
