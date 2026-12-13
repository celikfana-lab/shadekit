from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Tuple

import torch
from PIL import Image

from .concepts import choose_target, detect_source_concept
from .config import ShadeConfig
from .core import (
    LatentOptimizer,
    composite_full_resolution,
    fit_short_side,
    image_to_tensor,
    perturbation_preview,
    perturbation_stats,
    tensor_to_image,
)
from .glaze_core import GlazeAppOptimizer
from .metadata import alt_text_for, load_rgb_with_exif, save_protected
from .models import make_img2img, make_target, target_prompt
from .paper_core import (
    PaperOptimizer,
    choose_paper_destination,
    is_style_concept,
    paper_anchor_prompt,
    paper_square,
)
from .targets import TargetTable


@dataclass
class ShadeResult:
    image: Image.Image
    concept: Optional[str]
    target: str
    alt_text: str
    steps: int
    visuals: dict[str, Image.Image] = field(default_factory=dict)


def _diffusion_callback(progress):
    if progress is None:
        return None

    def cb(step, total, image):
        progress({
            "phase": "diffusion",
            "title": f"Diffusion denoising — step {step} of {total}",
            "image": image,
        })

    return cb


def _step_callback(progress, label: str, source: torch.Tensor):
    if progress is None:
        return None

    def cb(step, total, tensor):
        progress({
            "phase": "step",
            "title": f"{label} — step {step} of {total}",
            "image": tensor_to_image(tensor),
            "noise_image": perturbation_preview(source, tensor),
            "noise_stats": perturbation_stats(source, tensor),
        })

    return cb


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
        scheduler=None,
    ):
        self.pipe = pipe
        self.scheduler = scheduler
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

    def _shade_paper_single(
        self,
        image: Image.Image,
        target: str | None = None,
        source_concept: str | None = None,
        style: bool = False,
        auto: bool = True,
        steps: int | None = None,
        visualize: bool = False,
        progress=None,
    ) -> ShadeResult:
        """One poison pair from the Nightshade paper (N_p = 1).

        This is the paper objective for a single image: a same-category
        destination concept, one text-only anchor, 512-square crop, Adam 500,
        LPIPS p=0.07, squared latent L2.  The full N_p-anchor construction is
        in :func:`shadekit.paper_batch.shade_paper_zip`.
        """
        cfg = replace(self.config, steps=steps) if steps is not None else self.config
        concept = source_concept
        if concept is None and auto and target is None:
            concept = self._detect_concept(image)
        style = bool(style or is_style_concept(concept or ""))
        if target and concept and target.strip().lower() == concept.strip().lower():
            target = None
        if target is None:
            if concept is None:
                raise ValueError("Nightshade paper mode needs a source concept or a target")
            target = choose_paper_destination(concept, style=style, seed=cfg.seed)

        if progress:
            progress({"phase": "status", "text": "Preparing the paper's 512×512 square crop…"})
        square = paper_square(image, cfg.size)
        source_t = image_to_tensor(square, self.device, self.dtype)

        prompt = paper_anchor_prompt(target, style=style)
        if progress:
            progress({"phase": "status", "text": f"Generating the paper anchor image: {prompt}"})
        anchor_img = make_target(
            self.pipe,
            prompt,
            mode="txt2img",
            size=cfg.size,
            steps=cfg.target_steps,
            seed=cfg.seed,
        )
        if progress:
            progress({"phase": "target", "title": f"Anchor image — {target}", "image": anchor_img, "detail": prompt})
        anchor_t = image_to_tensor(anchor_img, self.device, self.dtype)

        opt = PaperOptimizer(self.vae, self.lpips_fn, cfg)
        adv = opt.optimize(
            source_t,
            anchor_t,
            on_step=_step_callback(progress, "Running the paper's Adam/LPIPS optimisation", source_t),
        )
        out = tensor_to_image(adv)
        visuals = {}
        if visualize:
            visuals = {
                "Original — paper 512×512 square crop": square,
                "Anchor image — destination concept": anchor_img,
                "Perturbation — the invisible change being added (amplified 8×; gray = no change)": perturbation_preview(source_t, adv),
                "Poison image — what gets saved": out,
            }
        if progress:
            progress({
                "phase": "final",
                "title": "Final poison image",
                "image": out,
                "noise_image": perturbation_preview(source_t, adv),
                "noise_stats": perturbation_stats(source_t, adv),
            })
        return ShadeResult(
            image=out,
            concept=concept,
            target=target,
            alt_text=alt_text_for(concept or "", target),
            steps=cfg.steps,
            visuals=visuals,
        )

    def _shade_glaze_app(self, image: Image.Image, steps: int | None = None, visualize: bool = False,
                         progress=None) -> ShadeResult:
        cfg = replace(self.config, steps=steps) if steps is not None else self.config
        small = fit_short_side(image, cfg.size)
        source_t = image_to_tensor(small, self.device, self.dtype)
        scheduler = self.scheduler
        if scheduler is None and self.pipe is not None:
            scheduler = self.pipe.scheduler
        if scheduler is None:
            raise ValueError("Glaze app mode needs a DDPM scheduler (or a diffusion pipeline)")
        if progress:
            progress({"phase": "status", "text": "Reading the image and preparing the protective texture…"})
        opt = GlazeAppOptimizer(self.vae, scheduler, self.lpips_fn, cfg)
        adv = opt.optimize(
            source_t,
            full_size=(image.height, image.width),
            on_step=_step_callback(progress, "Adding the invisible protective texture", source_t),
        )
        out = composite_full_resolution(image, source_t, adv)
        visuals = {}
        if visualize:
            visuals = {
                "Original — resized for processing": small,
                "Perturbation — the invisible change being added (amplified 8×; gray = no change)": perturbation_preview(source_t, adv),
                "Protected output — what gets saved": out,
            }
        if progress:
            progress({
                "phase": "final",
                "title": "Final protected image",
                "image": out,
                "noise_image": perturbation_preview(source_t, adv),
                "noise_stats": perturbation_stats(source_t, adv),
            })
        return ShadeResult(
            image=out,
            concept=None,
            target="untargeted (Glaze 2.2 app)",
            alt_text="",
            steps=cfg.steps,
            visuals=visuals,
        )

    def _shade_glaze_research(
        self,
        image: Image.Image,
        target: str | None = None,
        source_concept: str | None = None,
        prompt: str | None = None,
        auto: bool = True,
        steps: int | None = None,
        visualize: bool = False,
        progress=None,
    ) -> ShadeResult:
        cfg = replace(self.config, steps=steps) if steps is not None else self.config
        small = fit_short_side(image, cfg.size)
        if target is None:
            if not self.analyzers:
                raise ValueError("Glaze research mode needs a target style or analyzers for auto-selection")
            clip_adapter = self.analyzers[2]
            target = choose_target(
                source_concept or "artwork",
                cfg.glaze_style_candidates,
                clip_adapter,
            )
        if prompt is None:
            low = target.lower()
            prompt = target if low.startswith(("a ", "an ", "the ")) else f"a painting in the style of {target}"
        pipe = self.img2img or (make_img2img(self.pipe) if self.pipe is not None else None)
        if pipe is None:
            raise ValueError("Glaze research mode needs an img2img pipeline")
        if progress:
            progress({"phase": "status", "text": f"I'm generating a style target: {target}"})
        target_img = make_target(
            pipe,
            prompt,
            source=small,
            mode="img2img",
            size=cfg.size,
            steps=cfg.target_steps,
            strength=cfg.target_strength,
            seed=cfg.seed,
            on_diffusion_step=_diffusion_callback(progress),
        )
        target_img = target_img.resize(small.size, Image.Resampling.BILINEAR)
        if progress:
            progress({"phase": "target", "title": f"Style target — {target}", "image": target_img, "detail": prompt})
        source_t = image_to_tensor(small, self.device, self.dtype)
        target_t = image_to_tensor(target_img, self.device, self.dtype)
        opt = LatentOptimizer(self.vae, self.lpips_fn, cfg)
        adv = opt.optimize(
            source_t, target_t, full_size=(image.height, image.width),
            on_step=_step_callback(progress, "Matching the artwork to the style target", source_t),
        )
        out = composite_full_resolution(image, source_t, adv)
        visuals = {}
        if visualize:
            visuals = {
                "Original — resized for processing": small,
                "Style target — what the research mode is trying to move toward": target_img,
                "Perturbation — the invisible change being added (amplified 8×; gray = no change)": perturbation_preview(source_t, adv),
                "Protected output — what gets saved": out,
            }
        if progress:
            progress({
                "phase": "final",
                "title": "Final protected image",
                "image": out,
                "noise_image": perturbation_preview(source_t, adv),
                "noise_stats": perturbation_stats(source_t, adv),
            })
        return ShadeResult(
            image=out,
            concept=source_concept,
            target=target,
            alt_text="",
            steps=cfg.steps,
            visuals=visuals,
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
        visualize: bool = False,
        progress=None,
    ) -> ShadeResult:
        if self.config.family == "glaze":
            if self.config.glaze_mode == "app":
                return self._shade_glaze_app(image, steps, visualize=visualize, progress=progress)
            return self._shade_glaze_research(
                image,
                target=target,
                source_concept=source_concept,
                prompt=prompt,
                auto=auto,
                steps=steps,
                visualize=visualize,
                progress=progress,
            )
        if self.config.paper:
            return self._shade_paper_single(
                image,
                target=target,
                source_concept=source_concept,
                style=style,
                auto=auto,
                steps=steps,
                visualize=visualize,
                progress=progress,
            )
        small = fit_short_side(image, self.config.size)
        if progress:
            progress({"phase": "status", "text": "Reading the image and looking for the main concept…"})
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
        if progress:
            progress({"phase": "status", "text": f"I'm generating a target image of: {target}"})
        target_img = make_target(
            target_pipe,
            prompt,
            source=small if mode == "img2img" else None,
            mode=mode,
            size=self.config.size,
            steps=self.config.target_steps,
            strength=self.config.target_strength,
            seed=self.config.seed,
            on_diffusion_step=_diffusion_callback(progress),
        )
        target_img = target_img.resize(small.size, Image.Resampling.BILINEAR)
        if progress:
            progress({"phase": "target", "title": f"Target image — {target}", "image": target_img, "detail": prompt})

        source_t = image_to_tensor(small, self.device, self.dtype)
        target_t = image_to_tensor(target_img, self.device, self.dtype)

        cfg = replace(self.config, steps=steps) if steps is not None else self.config
        opt = LatentOptimizer(self.vae, self.lpips_fn, cfg)
        adv = opt.optimize(
            source_t, target_t, full_size=(image.height, image.width),
            on_step=_step_callback(progress, "Optimising the protective perturbation", source_t),
        )
        out = composite_full_resolution(image, source_t, adv)
        visuals = {}
        if visualize:
            visuals = {
                "Original — resized for processing": small,
                "Target image — what this mode is trying to move toward": target_img,
                "Perturbation — the invisible change being added (amplified 8×; gray = no change)": perturbation_preview(source_t, adv),
                "Protected output — what gets saved": out,
            }
        if progress:
            progress({
                "phase": "final",
                "title": "Final protected image",
                "image": out,
                "noise_image": perturbation_preview(source_t, adv),
                "noise_stats": perturbation_stats(source_t, adv),
            })
        return ShadeResult(
            image=out,
            concept=concept,
            target=target,
            alt_text=alt_text_for(concept or "", target),
            steps=cfg.steps,
            visuals=visuals,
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
