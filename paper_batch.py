from __future__ import annotations

import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable, Optional

from PIL import Image

from .batch import IMAGE_SUFFIXES, _safe_rel
from .concepts import caption_image
from .core import image_to_tensor, tensor_to_image
from .models import make_target
from .paper_core import (
    PaperOptimizer,
    choose_paper_destination,
    is_style_concept,
    paper_anchor_prompt,
    paper_square,
    select_paper_candidates,
)


@dataclass
class PaperBatchResult:
    zip_path: Path
    total: int
    processed: int
    failed: list[tuple[str, str]] = field(default_factory=list)
    seconds: float = 0.0
    report: str = ""
    source_concept: str = ""
    target: str = ""


def _caption(pipeline, image: Image.Image, source_concept: str) -> str:
    analyzers = getattr(pipeline, "analyzers", None)
    if analyzers:
        blip_model, blip_processor, _ = analyzers
        try:
            return caption_image(
                image,
                blip_model,
                blip_processor,
                device=getattr(pipeline, "analyzer_device", None) or pipeline.device,
                prefix="a photo of",
            )
        except Exception:
            pass
    return f"a photo of {source_concept}"


def shade_paper_zip(
    pipeline,
    zip_path: str | Path,
    out_path: str | Path,
    source_concept: str | None = None,
    target: str | None = None,
    style: bool = False,
    num: int | None = None,
    auto: bool = True,
    progress: Optional[Callable[[int, int, str, float], None]] = None,
) -> PaperBatchResult:
    """Nightshade §5.3 Algorithm 1 over a ZIP of natural images.

    Each selected image is paired with one generated anchor image.  The
    candidate prompts are ranked with CLIP against the source concept and
    sampled from the top ``paper_pool`` (the paper's 5K pool).  N_p is
    ``num`` / ``config.paper_n``, capped by the number of usable images.
    """
    cfg = pipeline.config
    if not cfg.paper:
        raise ValueError("shade_paper_zip requires a paper config")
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
        names: list[str] = []
        images: list[Image.Image] = []
        texts: list[str] = []
        with tempfile.TemporaryDirectory(prefix="shadekit-paper-") as td:
            tmp = Path(td)
            for idx, member in enumerate(members):
                rel = _safe_rel(member.filename)
                if rel is None:
                    continue
                try:
                    path = tmp / f"in-{idx}{rel.suffix.lower()}"
                    path.write_bytes(zin.read(member))
                    img = Image.open(path).convert("RGB")
                    img = paper_square(img, cfg.size)
                except Exception as exc:  # noqa: BLE001
                    failed.append((str(rel), str(exc)))
                    continue
                names.append(str(rel))
                images.append(img)

            total_available = len(images)
            if total_available == 0:
                raise ValueError("no readable images in the ZIP")

            if source_concept is None:
                if not auto:
                    raise ValueError("supply source_concept for paper dataset mode")
                # The source concept is normally supplied; fall back to the
                # first caption if the caller asked for auto.
                source_concept = _caption(pipeline, images[0], "artwork").replace("a photo of ", "", 1).strip()
            style = bool(style or is_style_concept(source_concept))
            if target is None:
                target = choose_paper_destination(source_concept, style=style, seed=cfg.seed)

            for img in images:
                texts.append(_caption(pipeline, img, source_concept))

            clip_adapter = None
            analyzers = getattr(pipeline, "analyzers", None)
            if analyzers:
                clip_adapter = analyzers[2]
            n = min(int(num or cfg.paper_n), total_available)
            selected = select_paper_candidates(
                images,
                texts,
                source_concept,
                n,
                clip_adapter=clip_adapter,
                pool_size=cfg.paper_pool,
                seed=cfg.seed,
            )
            total = len(selected)
            report = [
                f"shadekit Nightshade paper dataset: {src.name}",
                f"source concept: {source_concept}",
                f"destination concept: {target}",
                f"candidates available: {total_available}",
                f"N_p (poison pairs): {total}",
                f"crop: {cfg.size}x{cfg.size} center",
                f"optimizer: Adam {cfg.steps} steps, squared L2 latent, LPIPS p={cfg.lpips_budget}",
                "",
            ]
            processed = 0
            if progress:
                progress(0, total, "", 0.0)

            opt = PaperOptimizer(pipeline.vae, pipeline.lpips_fn, cfg)
            anchor_prompt = paper_anchor_prompt(target, style=style)
            with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                for i, candidate in enumerate(selected, 1):
                    try:
                        anchor_img = make_target(
                            pipeline.pipe,
                            anchor_prompt,
                            mode="txt2img",
                            size=cfg.size,
                            steps=cfg.target_steps,
                            seed=cfg.seed + i,
                        )
                        source_t = image_to_tensor(candidate.image, pipeline.device, pipeline.dtype)
                        anchor_t = image_to_tensor(anchor_img, pipeline.device, pipeline.dtype)
                        adv = opt.optimize(source_t, anchor_t)
                        poison = tensor_to_image(adv)
                        stem = Path(names[candidate.index]).stem
                        rel_out = f"poison/{i:03d}_{stem}.png"
                        zout.writestr(rel_out, _png_bytes(poison))
                        zout.writestr(
                            f"poison/{i:03d}_{stem}.txt",
                            candidate.text.strip() + "\n",
                        )
                        zout.writestr(f"anchors/{i:03d}.png", _png_bytes(anchor_img))
                        report.append(
                            f"OK\t{names[candidate.index]}\t{prompt_line(candidate.text, candidate.score)}"
                        )
                        processed += 1
                    except Exception as exc:  # noqa: BLE001 - per-image failure
                        failed.append((names[candidate.index], str(exc)))
                        report.append(f"FAIL\t{names[candidate.index]}\t{exc}")
                    if progress:
                        progress(i, total, names[candidate.index], time.time() - started)

                report.append("")
                report.append(f"processed: {processed}/{total}")
                if failed:
                    report.append(f"failed: {len(failed)}")
                zout.writestr("paper-report.txt", "\n".join(report) + "\n")

    return PaperBatchResult(
        zip_path=out,
        total=total,
        processed=processed,
        failed=failed,
        seconds=time.time() - started,
        report="\n".join(report),
        source_concept=source_concept or "",
        target=target or "",
    )


def prompt_line(text: str, score: float) -> str:
    return f"{text} (CLIP {score:.4f})"


def _png_bytes(image: Image.Image) -> bytes:
    import io

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()
