from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Tuple

from PIL import Image

from .concepts import choose_target, detect_source_concept
from .config import ShadeConfig
from .core import (
    LatentOptimizer,
    composite_full_resolution,
    fit_short_side,
    image_to_tensor,
)
from .metadata import alt_text_for, load_rgb_with_exif, save_protected
from .models import make_img2img, make_target, target_prompt
from .targets import TargetTable


@dataclass
class ShadeResult:
    image: Image.Image
    concept: Optional[str]
    target: str
    alt_text: str
    steps: int


class ShadePipeline:
    def __init__(
        self,
        pipe,
        vae,
        lpips_fn,
        config: ShadeConfig | None = None,
        img2img=None,
        analyzers: Optional[Tuple] = None,
        target_table: Optional[TargetTable] = None,
    ):
        self.pipe = pipe
        self.vae = vae
        self.lpips_fn = lpips_fn
        self.config = config or ShadeConfig()
        self.device = str(next(vae.parameters()).device)
        self.dtype = next(vae.parameters()).dtype
        self.img2img = img2img
        self.analyzers = analyzers
        self.target_table = target_table
        self.analyzer_device = None
        if analyzers:
            self.analyzer_device = str(next(analyzers[0].parameters()).device)
        self.last_concept: str | None = None
        self.last_target: str | None = None

    def _detect_concept(self, image: Image.Image) -> str:
        if not self.analyzers:
            raise ValueError("auto concept detection needs analyzers (BLIP + CLIP)")
        blip_model, blip_processor, clip_adapter = self.analyzers
        return detect_source_concept(
            image,
            blip_model,
            blip_processor,
            clip_adapter,
            device=self.analyzer_device,
        )

    def _choose_target(self, concept: str) -> str:
        if self.target_table and self.target_table.lookup(concept):
            return self.target_table.lookup(concept)  # type: ignore[return-value]
        if not self.analyzers:
            raise ValueError("auto target selection needs analyzers (CLIP) or a target table")
        clip_adapter = self.analyzers[2]
        candidates = self.target_table.concepts if self.target_table and self.target_table.concepts else self.config.target_candidates
        candidate_embs = None
        if self.target_table is not None and getattr(self.target_table, "embeddings", None) is not None:
            candidate_embs = self.target_table.embeddings
        return choose_target(
            concept,
            candidates,
            clip_adapter,
            table=self.target_table,
            candidate_embs=candidate_embs,
        )

    def shade_with_info(
        self,
        image: Image.Image,
        target: str | None = None,
        style: bool = False,
        source_concept: str | None = None,
        prompt: str | None = None,
        auto: bool = True,
        steps: int | None = None,
    ) -> ShadeResult:
        small = fit_short_side(image, self.config.size)
        concept = source_concept
        if concept is None and auto and target is None:
            concept = self._detect_concept(small)
        if target is None:
            if concept is None:
                raise ValueError("provide target= or source_concept= or auto=True with analyzers")
            target = self._choose_target(concept)
        self.last_concept = concept
        self.last_target = target

        prompt = prompt or target_prompt(target, style=style)
        mode = self.config.target_mode
        if mode == "img2img" and self.img2img is None:
            self.img2img = make_img2img(self.pipe)
        target_pipe = self.img2img if mode == "img2img" else self.pipe
        target_img = make_target(
            target_pipe,
            prompt,
            source=small if mode == "img2img" else None,
            mode=mode,
            size=self.config.size,
            steps=self.config.target_steps,
            strength=self.config.target_strength,
            seed=self.config.seed,
        )
        target_img = target_img.resize(small.size, Image.Resampling.BILINEAR)

        source_t = image_to_tensor(small, self.device, self.dtype)
        target_t = image_to_tensor(target_img, self.device, self.dtype)

        cfg = replace(self.config, steps=steps) if steps is not None else self.config
        opt = LatentOptimizer(self.vae, self.lpips_fn, cfg)
        adv = opt.optimize(source_t, target_t, full_size=(image.height, image.width))
        out = composite_full_resolution(image, source_t, adv)
        return ShadeResult(
            image=out,
            concept=concept,
            target=target,
            alt_text=alt_text_for(concept or "", target),
            steps=cfg.steps,
        )

    def shade(
        self,
        image: Image.Image,
        target: str | None = None,
        style: bool = False,
        source_concept: str | None = None,
        prompt: str | None = None,
        auto: bool = True,
        steps: int | None = None,
    ) -> Image.Image:
        return self.shade_with_info(
            image,
            target=target,
            style=style,
            source_concept=source_concept,
            prompt=prompt,
            auto=auto,
            steps=steps,
        ).image

    def shade_file(
        self,
        input_path: str,
        output_path: str,
        **kwargs,
    ) -> ShadeResult:
        image, exif = load_rgb_with_exif(input_path)
        result = self.shade_with_info(image, **kwargs)
        save_protected(result.image, output_path, exif=exif, alt_text=result.alt_text)
        return result
