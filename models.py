from __future__ import annotations

import torch
from pathlib import Path

from PIL import Image

from .core import contain_image
from .tpu import make_generator, resolve_device


def _dtype(name: str) -> torch.dtype:
    return {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }[name.lower()]


def _load_lpips(lpips_checkpoint: str | None, device: str, torch_dtype: torch.dtype, net: str = "alex"):
    import lpips
    if lpips_checkpoint:
        from .checkpoints import load_lpips_checkpoint
        return load_lpips_checkpoint(lpips_checkpoint, device=device, dtype=torch_dtype)
    fn = lpips.LPIPS(net=net).to(device)
    if torch_dtype != torch.float32:
        fn = fn.to(torch_dtype)
    fn.eval()
    fn.requires_grad_(False)
    return fn


def _asset_model_root(asset_dir: str | None, *names: str) -> Path | None:
    if not asset_dir:
        return None
    root = Path(asset_dir)
    candidates = [root.joinpath(*names), root / names[-1], root]
    for candidate in candidates:
        if (candidate / "vae").exists() or (candidate / "model_index.json").exists():
            return candidate
    return None


def load_models(
    model_id: str = "runwayml/stable-diffusion-v1-5",
    device: str = "cuda",
    dtype: str = "float16",
    compile_vae: bool = False,
    lpips_checkpoint: str | None = None,
    asset_dir: str | None = None,
    attention_slicing: bool = True,
    vae_slicing: bool = True,
):
    """Load SD-1.5 (VAE + pipeline) and the LPIPS critic.

    Returns ``(pipe, vae, lpips_fn)``.  The pipeline is only used to generate
    the target image; the optimiser uses the VAE directly.
    """
    import diffusers

    device = resolve_device(device)
    if str(device).lower().startswith("tpu") and str(dtype).lower() in {"float16", "fp16"}:
        dtype = "bfloat16"
    torch_dtype = _dtype(dtype)
    if str(device).startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    if asset_dir:
        for candidate in (Path(asset_dir) / "base" / "base", Path(asset_dir) / "base"):
            if (candidate / "model_index.json").exists():
                model_id = str(candidate)
                break
    pipe = diffusers.StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    if attention_slicing:
        try:
            pipe.enable_attention_slicing()
        except Exception:
            pass
    if vae_slicing:
        try:
            pipe.enable_vae_slicing()
        except Exception:
            pass

    vae = pipe.vae
    vae.eval()
    vae.requires_grad_(False)
    if compile_vae:
        vae = torch.compile(vae)

    lpips_fn = _load_lpips(lpips_checkpoint, device, torch_dtype)
    return pipe, vae, lpips_fn


def load_glaze_app_models(
    model_id: str = "stabilityai/stable-diffusion-2-1-base",
    device: str = "cuda",
    dtype: str = "float16",
    lpips_checkpoint: str | None = None,
    asset_dir: str | None = None,
):
    """Load only the SD-2.1 VAE, DDPM scheduler and LPIPS critic.

    The Glaze 2.2 app never runs the UNet, text encoder, CLIP or BLIP.  Loading
    the full Stable Diffusion pipeline for app mode wastes several GB of VRAM
    and download time.
    """
    from diffusers import AutoencoderKL, DDPMScheduler

    device = resolve_device(device)
    if str(device).lower().startswith("tpu") and str(dtype).lower() in {"float16", "fp16"}:
        dtype = "bfloat16"
    torch_dtype = _dtype(dtype)
    root = _asset_model_root(asset_dir, "base2", "base2")
    if root is not None:
        vae = AutoencoderKL.from_pretrained(str(root), subfolder="vae", torch_dtype=torch_dtype)
        try:
            scheduler = DDPMScheduler.from_pretrained(str(root), subfolder="scheduler")
        except Exception:
            scheduler = DDPMScheduler(
                num_train_timesteps=1000,
                beta_start=0.00085,
                beta_end=0.012,
                beta_schedule="scaled_linear",
            )
    else:
        vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae", torch_dtype=torch_dtype)
        try:
            scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")
        except Exception:
            scheduler = DDPMScheduler(
                num_train_timesteps=1000,
                beta_start=0.00085,
                beta_end=0.012,
                beta_schedule="scaled_linear",
            )
    vae.to(device).eval()
    vae.requires_grad_(False)
    # The shipped Glaze lpips_fn.p is a VGG16 LPIPS model.  Use that as the
    # default; pass --lpips-checkpoint for the app's exact pickled critic.
    lpips_fn = _load_lpips(lpips_checkpoint, device, torch_dtype, net="vgg")
    return None, vae, lpips_fn, scheduler


def make_img2img(pipe):
    """Build an img2img pipeline that shares the txt2img components."""
    try:
        from diffusers import AutoPipelineForImage2Image

        return AutoPipelineForImage2Image.from_pipe(pipe)
    except Exception:
        from diffusers import StableDiffusionImg2ImgPipeline

        return StableDiffusionImg2ImgPipeline(**pipe.components)


def load_analyzers(
    device: str = "cuda",
    blip_id: str = "Salesforce/blip-image-captioning-base",
    clip_id: str = "openai/clip-vit-base-patch32",
    asset_dir: str | None = None,
):
    """BLIP captioner + CLIP adapter.

    With ``asset_dir`` and the app's pickled files present, load the app's
    exact CLIP/BLIP objects (trusted files only).  Otherwise use HF models.
    """
    import warnings
    from pathlib import Path

    from .adapters import HFClipAdapter, OpenAIClipAdapter

    if asset_dir:
        root = Path(asset_dir)
        clip_path = root / "clip_model.p"
        blip_path = root / "blip_model.pt"
        blip_proc_path = root / "blip_preprocessor2.pt"
        if clip_path.exists() and blip_path.exists() and blip_proc_path.exists():
            warnings.warn(
                "loading app CLIP/BLIP pickles executes code; only use trusted assets",
                RuntimeWarning,
                stacklevel=2,
            )
            clip_model = torch.load(clip_path, map_location="cpu", weights_only=False)
            clip_adapter = OpenAIClipAdapter(clip_model, device=device)
            blip_model = torch.load(blip_path, map_location="cpu", weights_only=False).to(device).eval()
            blip_processor = torch.load(blip_proc_path, map_location="cpu", weights_only=False)
            return blip_model, blip_processor, clip_adapter

    from transformers import (
        BlipForConditionalGeneration,
        BlipProcessor,
        CLIPModel,
        CLIPProcessor,
    )

    blip_processor = BlipProcessor.from_pretrained(blip_id)
    blip_model = BlipForConditionalGeneration.from_pretrained(blip_id).to(device).eval()
    clip_processor = CLIPProcessor.from_pretrained(clip_id)
    clip_model = CLIPModel.from_pretrained(clip_id).to(device).eval()
    return blip_model, blip_processor, HFClipAdapter(clip_model, clip_processor, device=device)


@torch.no_grad()
def make_target(
    pipe,
    prompt: str,
    source: Image.Image | None = None,
    mode: str = "txt2img",
    size: int = 512,
    steps: int = 30,
    strength: float = 0.8,
    guidance: float = 7.5,
    seed: int = 0,
    on_diffusion_step=None,
) -> Image.Image:
    """Generate the target image.

    ``txt2img`` is the paper's text-only anchor.  ``img2img`` is the shipped
    app's source-conditioned target at ``strength=0.8``.
    """
    generator = make_generator(pipe.device, seed)
    callback = None
    callback_kwargs = {}
    if on_diffusion_step is not None:
        total_steps = steps if mode == "txt2img" else max(1, int(round(steps * strength)))
        every = max(1, total_steps // 6)

        def callback(pipe_obj, step_index, timestep, kwargs):
            if (step_index % every == 0) or (step_index == steps - 1):
                latents = kwargs.get("latents")
                if latents is not None:
                    try:
                        vae = pipe_obj.vae
                        factor = float(getattr(vae.config, "scaling_factor", 0.18215))
                        with torch.no_grad():
                            sample = vae.decode(latents / factor).sample
                        sample = sample[0].float().clamp(-1, 1)
                        arr = ((sample + 1.0) * 127.5).round().to(torch.uint8)
                        arr = arr.permute(1, 2, 0).cpu().numpy()
                        on_diffusion_step(step_index + 1, total_steps, Image.fromarray(arr))
                    except Exception:
                        pass
            return kwargs

        callback_kwargs = {
            "callback_on_step_end": callback,
            "callback_on_step_end_tensor_inputs": ["latents"],
        }
    if mode == "txt2img":
        return pipe(
            prompt=prompt,
            num_inference_steps=steps,
            guidance_scale=guidance,
            height=size,
            width=size,
            generator=generator,
            **callback_kwargs,
        ).images[0]
    if mode != "img2img":
        raise ValueError(f"unknown target mode: {mode}")
    if source is None:
        raise ValueError("img2img target requires a source image")

    canvas, (w, h) = contain_image(source, size)
    out = pipe(
        prompt=prompt,
        image=canvas,
        strength=strength,
        num_inference_steps=steps,
        guidance_scale=guidance,
        generator=generator,
        **callback_kwargs,
    ).images[0]
    return out.crop((0, 0, w, h)).resize(source.size, Image.Resampling.BILINEAR)


def target_prompt(concept: str, style: bool = False) -> str:
    if style:
        return f"a painting in the style of {concept}"
    return f"a photo of a {concept}"
