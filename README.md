# shadekit

Clean-room, library-first implementation of Nightshade- and Glaze-style image
protection.

Nightshade follows [arXiv:2310.13828](https://arxiv.org/abs/2310.13828).
`nightshade-paper` runs the paper's per-image objective (N_p=1); the
`shadekit paper` command runs Algorithm 1 over a dataset with N_p anchors.
Glaze app mode follows the reverse-engineered **Glaze 2.2** shipping path:
untargeted VAE/diffusion round-trip + sign-PGD + LPIPS. Glaze research mode
follows the paper's targeted style-transfer method
([arXiv:2302.04222](https://arxiv.org/abs/2302.04222)).

`shadekit` is **not** affiliated with the University of Chicago, and it does
**not** bundle or redistribute the Nightshade or Glaze apps, their models, or
their encrypted assets. It implements the methods independently.

**New here?** [Full Colab install and usage guide →](docs/colab.md)

## What it does

`shadekit` optimises a small perturbation on an image so it is less useful as
training data for a text-to-image model, while staying visually close under an
LPIPS budget. It contains two independent families:

**Nightshade-style** — concept-to-target:

```text
image -> BLIP caption -> NLTK nouns -> CLIP concept
      -> CLIP-neighbour target (optional table)
      -> SD-1.5 img2img target
      -> VAE-latent + LPIPS PGD/Adam optimisation
      -> full-resolution output + ALT sidecar
```

**Glaze-style** — two very different paths:

```text
Glaze app:      image -> VAE encode -> DDPM noise t=50 -> decode
                       -> untargeted distance + LPIPS clamp -> sign-PGD

Glaze research: image + style prompt -> img2img target
                       -> VAE-latent match -> Adam + LPIPS penalty
```

The Glaze app path has **no target concept** and **no mask**. It is the path the
shipped 2.2 GUI actually runs. The research path is the paper-shaped targeted
design; see [docs/glaze-app-vs-research.md](docs/glaze-app-vs-research.md).

## Methods at a glance

> **Status:** v0.2.0, unit tests passing. Glaze app mode is a clean-room
> reimplementation, not a byte-identical port. Real T4/P100/Colab execution is
> still unverified. See [Limitations](#limitations-and-known-gaps).

| Method | Target | Optimizer | Default | Use it for |
|---|---|---|---|---|
| `nightshade-app` | concept → img2img | PGD | 100 steps | targeted poison, app-like |
| `nightshade-paper` | concept → txt2img | Adam | 500 steps | Nightshade paper (single image, N_p=1) |
| `glaze-app` | **none** (untargeted) | sign-PGD | 150 steps | what Glaze 2.2 actually runs |
| `glaze-research` | style prompt → img2img | Adam | 500 steps | paper-style targeted Glaze |

Glaze app mode is not the paper algorithm. It maximizes the distance between a
stochastic VAE/diffusion round-trip of the protected image and the same
round-trip of the original, with an LPIPS clamp. Glaze research mode builds a
style-transferred target and matches its latent, which is the paper's design.

## Features

- Nightshade: BLIP caption → NLTK POS filter → CLIP concept ranking
- CLIP-neighbour target selection (ranks 5–10, deterministic seed)
- optional source→target table, including 178×512 embeddings
- SD-1.5 **img2img** (app-style) or **txt2img** (paper-style) target
- full Nightshade Algorithm 1: CLIP top-K prompts, N_p anchors, 512×512 square crops,
  one anchor per image, Adam 500, squared latent L2, LPIPS p=0.07
- PGD (default) and Adam optimisers
- exact app presets: `LOW`/`DEFAULT`/`HIGH` × render quality 0–3
- target-difference mask with 5%/30% fallback
- torchvision resize round-trip for non-square images
- full-resolution compositing
- EXIF-preserving output + ALT-text sidecar
- optional app CLIP/BLIP and `lpips_fn.p` loading from a local asset folder
- Glaze app mode defaults to the VGG16 LPIPS net used by the shipped app; pass
  `--lpips-checkpoint` for the exact pickled critic
- asset ZIP ingest and manifest download
- BYOK decryption for a user-supplied `full_asset3.p`
- Glaze 2.2 app mode: untargeted VAE round-trip at t=50, exact recovered presets
- Glaze research mode: style prompt → img2img target → Adam latent matching
- rate-limited Danbooru test-image fetcher (bring your own user agent)

## Install

```bash
git clone https://github.com/celikfana-lab/shadekit
cd shadekit
pip install -e '.[models]'
python -c "import nltk; nltk.download('averaged_perceptron_tagger_eng')"
```

For the app’s exact CLIP pickle, also install OpenAI CLIP:

```bash
pip install git+https://github.com/openai/CLIP.git
```

## Which mode should I use?

- **Glaze 2.2 app** if you want to reproduce what the current Glaze GUI does.
  It is untargeted, fast, and needs only a VAE.
- **Glaze research** if you want the paper's targeted style-cloak design and
  can afford Adam/500 steps plus a style-transfer target.
- **Nightshade app/paper** for the concept-to-target poison.

There is no guarantee. Measure on your own images and keep expectations
calibrated: Glaze 2.2 is not the paper, and the paper's numbers do not transfer
to every image or model.

## Glaze app vs Glaze research

```python
from shadekit import ShadeConfig

cfg = ShadeConfig.glaze_app(level="DEFAULT", render_quality=1)  # 150 steps, LPIPS .022
cfg = ShadeConfig.glaze_research()                              # Adam, 500, LPIPS .05
```

| | Glaze 2.2 app | Glaze research |
|---|---|---|
| objective | untargeted VAE round-trip distance | match style-transferred target latent |
| target | none | style prompt → img2img |
| optimizer | sign-PGD | Adam |
| steps | 80 / 150 / 150 / 300 (+50 HIGH) | 500 |
| LPIPS | .012 / .022 / .07 | .05 |
| lr | .01 / .01 / .03 | .01 (not specified by paper) |
| mask | never | never |
| models | SD-2.1 VAE + LPIPS | SD-1.5 + img2img + LPIPS |

```bash
# what Glaze 2.2 actually runs
shadekit shade art.png --method glaze-app --preset DEFAULT

# paper-style targeted Glaze
shadekit shade art.png --method glaze-research   --target "an oil painting by Vincent van Gogh"
```

Details: [docs/glaze-app-vs-research.md](docs/glaze-app-vs-research.md).

## Nightshade app vs paper mode

```python
from shadekit import ShadeConfig

cfg = ShadeConfig.app(level="DEFAULT", render_quality=0)  # PGD, img2img, mask, 100 steps
cfg = ShadeConfig.paper()                                # Adam, txt2img, no mask, 500 steps
```

| | Nightshade app | Nightshade paper |
|---|---|---|
| optimizer | PGD | Adam |
| steps | 100–700 | 500 |
| target image | img2img, strength 0.8 | txt2img anchor |
| mask | on | off |
| target steps | 30 | 50 |
| LPIPS | 0.07 | 0.07 |
| feature distance | VAE latent L2 | **squared** VAE latent L2 |
| crop | short side + full-res composite | 512×512 center crop |
| extra L∞ clamp | yes | none (LPIPS only) |
| lr | 0.1 | 0.01 (not specified by paper) |

CLI:

```bash
# one image: the paper objective with N_p = 1
shadekit shade my-art.png --target cat --mode paper --lr 0.01

# full Algorithm 1: N_p poison pairs, N_p anchors
shadekit paper --zip my-art.zip --out poisoned.zip \
  --concept "my art style" --target cat --num 50
```

`nightshade-paper` (single image) uses the paper's 512×512 center crop, Adam
500, squared latent L2, and LPIPS p=0.07 with no extra per-pixel clamp. The
`paper` command additionally implements the dataset-level steps: CLIP-ranked
prompt selection from the top 5K pool, random sampling of N_p prompts, N_p
anchors, and one anchor per image.

**What is still an assumption:** the paper does not publish Adam's learning
rate or the LPIPS penalty weight, so `lr=0.01` and `alpha=500` are explicit
starting points. The paper's 5K LAION prompt pool is replaced by the images and
captions you supply; N_p is capped by the number of images in the ZIP. The
feature extractor `F` is the VAE latent mean used by the official research
release.

**Paper vs. reference release:** the paper specifies LPIPS + Adam for the
perturbation; the official research release uses an L∞ budget + sign-PGD. This
mode follows the paper, not the reference release.

## Speed

**Full install and troubleshooting guide:** [docs/colab.md](docs/colab.md)

Approximate wall-clock time on a Colab T4, one image, from a user benchmark:

| Run | Low | Mid | High |
|---|---:|---:|---:|
| Glaze | 30–40 s | 70–80 s | 190–210 s |
| Nightshade | 40–50 s | 80–90 s | 190–220 s |

These are not a controlled comparison against the official desktop apps; they
are the times observed for this clean-room implementation.

### Why is it faster than the original?

The official apps are full desktop programs. They load PyQt, the target/style
pipeline, CLIP/BLIP, encrypted tables and extra models even when the selected
path does not need them. `shadekit`:

- loads only the models for the chosen research path,
- uses SD-2.1 VAE-only for Glaze app mode,
- caches target latents and batches EOT crops,
- avoids the desktop GUI/PyInstaller/Windows overhead,
- runs on a fresh Colab GPU with no local desktop load.

The separate analysis of the shipped binaries is why the clean implementation
knows which parts are actually used; proprietary code and assets are not
included here.

### Why it is better than the official app

The **Research** modes are the better implementation because they follow the
papers instead of the app shortcuts:

- the Glaze 2.2 app is untargeted and does not run its target-style code;
- the Nightshade app uses a different, app-specific recipe from its paper;
- Research mode runs the documented recipe without silently cutting those
  corners.

It is also faster: the benchmark above is 30–220 seconds on a T4, while the
official Nightshade app’s own UI advertises roughly 30–180 **minutes**. A fresh
Colab GPU also means the work is off your local machine, with no local load,
thermal throttling, or Windows overhead.

The better implementation is not a universal guarantee of protection for every
image; that still needs measurement. But it is the better way to run the
research method, and it is much faster than the official app.

The Nightshade/research optimiser already caches target latents, batches EOT
crops, and avoids per-step host syncs. The remaining knobs:

| Knob | Effect |
|---|---|
| fewer `steps` | biggest win; 100 is often enough for a first pass |
| `--fast` / **Fast mode** | caps at 150 steps, LPIPS every 2 steps, skips the full-res resize round-trip |
| `--no-slicing` / **Memory slicing off** | less chunking, more VRAM, slightly faster |
| `lpips_every=2` | LPIPS is a large part of each step |
| `resize_roundtrip=False` | saves a full-res up/down interpolation per step on non-square images |
| `compile_vae=True` | `torch.compile` the VAE (may recompile on shape changes) |

`--fast` is an approximation: it changes the optimiser schedule and can reduce
potency. Measure before using it for a final asset.

**Memory slicing** is not an approximation. It splits attention/VAE work into
chunks: lower VRAM, slightly slower, same model and objective. Floating-point
order can differ, so outputs aren’t bit-identical, but the math is the same.
With ~3.8 GB used on a T4, disable it for speed; re-enable it if you OOM.

## Background

[Why the app differs from the paper](docs/nightshade-app-vs-paper.md) — redacted notes; no app code, assets, or keys.

## TPU v5e with TorchTPU

Research modes can run natively on a TPU v5e VM through
[TorchTPU](https://github.com/google-pytorch/torch_tpu), without `torch_xla`:

```bash
pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu
shadekit shade art.png --method nightshade-paper --target cat \
  --device tpu --dtype bfloat16
```

Or in the widget:

```python
from shadekit.colab_ui import launch
launch(device="tpu", dtype="bfloat16")
```

TorchTPU registers a real `"tpu"` device; do not use XLA-specific APIs. Use
`bfloat16`, keep shapes stable, and expect the first step to compile. On TPU,
turn off **Debug logs** and **See it think** — both force host syncs. Details:
[docs/tpu-v5e.md](docs/tpu-v5e.md).

## Colab UI

Open [notebooks/ShadeKit_Colab.ipynb](notebooks/ShadeKit_Colab.ipynb) in Colab,
or paste this into a GPU notebook:

```python
!git clone https://github.com/celikfana-lab/shadekit 2>/dev/null || true
%cd /content/shadekit
!git pull --ff-only
!pip install -q -e .
!pip install -q diffusers transformers accelerate lpips nltk timm cryptography ipywidgets

from shadekit.colab_ui import launch
launch()
```

First-run downloads depend on the selected method: Glaze app mode normally
loads only the SD-2.1 VAE, scheduler and LPIPS (roughly 1 GB), while Nightshade
and Glaze research load SD-1.5 (~4 GB) and optionally BLIP/CLIP (~1.6 GB).
Warnings about `torchao`, `torch_dtype`, `pretrained`, or HF auth are harmless.

The UI opens in **Easy mode (research only)**: upload, type what the artwork
is in your own words, choose “protect my style” or “protect a concept”, choose
Quick/Balanced/Strong, and press the button. All technical controls are hidden. It shows the random
concept/style it will use and explains why in plain language. Switch Easy mode
off for the advanced controls and the App-mode warnings.

The UI has a **Method** switch:

- **Glaze 2.2 app** — untargeted VAE round-trip, sign-PGD, no target. Only the
  VAE/LPIPS controls are active.
- **Glaze research** — target style prompt, style-transfer img2img target,
  Adam 500, LPIPS .05.
- **Nightshade app** — concept → img2img, PGD, target mask.
- **Nightshade paper** — concept → txt2img, Adam 500, no mask.

For Nightshade the UI distinguishes **Concept** (what the image is) from
**Target** (what the poison points to). The optional **Source tag** fills the
concept/ALT field; if it is empty and auto is off, Concept shows `—`.

The UI gives you:

- upload / preview original + protected art
- method switch: Glaze app/research or Nightshade app/paper
- intensity, render quality, optimizer, steps, LPIPS budget, mask (where relevant)
- optional auto concept/target
- **Vary target each run**: randomizes the diffusion seed (on by default); turn
  it off for reproducible targets
- **See it think**: a live horizontal storyboard under the download button,
  with arrows (`image › image › image`), showing what the current mode is doing —
  diffusion denoising, target image, optimisation steps, then the final output.
  It also shows the actual perturbation as an exaggerated colour image, plus
  plain-language amplitude/pixel-coverage numbers
- a live elapsed timer and total shading time
- **Bulk ZIP** tab: the same Easy/Advanced settings panel stays visible, so
  ZIP runs use the same goal, strength, and advanced options; upload a ZIP,
  watch the image progress bar (`3 / 40 images`), download a new ZIP
- download link/button

Models load on the first run; the timer counts only the shading step.

### T4 smoke test

For the fastest Colab check, use Glaze app mode and 10 steps:

```python
from shadekit.colab_ui import launch
launch()
# Method: Glaze 2.2 app
# Intensity: DEFAULT
# Render quality: 1
# Steps: 10
# See it think: on (optional)
```

Expected first-run download: SD-2.1 VAE + VGG LPIPS, no BLIP/CLIP. If the VGG
LPIPS download is a problem, pass the exact app critic:

```python
launch(lpips_checkpoint="/content/path/to/lpips_fn.p")
```

Or run the same test from the CLI:

```bash
shadekit shade art.png --method glaze-app --steps 10
```

Once that works, repeat at the real default 150 steps.

## Quick start

```python
from PIL import Image
from shadekit import ShadeConfig
from shadekit.models import load_analyzers, load_models
from shadekit.pipeline import ShadePipeline

pipe, vae, lpips_fn = load_models(device="cuda", dtype="float16")
analyzers = load_analyzers(device="cuda")  # HF BLIP + CLIP
cfg = ShadeConfig()                        # app DEFAULT, 100 steps
app = ShadePipeline(pipe, vae, lpips_fn, cfg, analyzers=analyzers)

img = Image.open("my-art.png").convert("RGB")
result = app.shade_file("my-art.png", "my-art-protected.png")
print(result.concept, result.target)
print(result.alt_text)
```

Glaze 2.2 app mode is lighter and does not need a target or BLIP/CLIP:

```python
from shadekit import ShadeConfig
from shadekit.models import load_glaze_app_models
from shadekit.pipeline import ShadePipeline

_, vae, lpips_fn, scheduler = load_glaze_app_models(device="cuda", dtype="float16")
cfg = ShadeConfig.glaze_app(level="DEFAULT", render_quality=1)
app = ShadePipeline(None, vae, lpips_fn, cfg, scheduler=scheduler)
app.shade_file("my-art.png", "my-art-glaze-app.png")
```

`shade_file` copies EXIF, normalises orientation, and writes
`my-art-protected.png.txt` when an ALT tag exists. Glaze app/research outputs do
not invent one.

## CLI

```bash
# app default
shadekit shade my-art.png --target cat --out protected.png

# app presets
shadekit shade my-art.png --target cat --preset DEFAULT --render-quality 0
shadekit shade my-art.png --target cat --preset HIGH --render-quality 3

# paper-style run
shadekit shade my-art.png --target cat \
  --optimizer adam --steps 500 --lr 0.01 \
  --target-mode txt2img --no-mask

# auto concept + target
shadekit shade my-art.png --auto --preset DEFAULT

# what Glaze 2.2 actually runs (untargeted, no target needed)
shadekit shade my-art.png --method glaze-app --preset DEFAULT

# paper-style targeted Glaze
shadekit shade my-art.png --method glaze-research \
  --target "an oil painting by Vincent van Gogh"
```

## Bulk ZIP

CLI:

```bash
shadekit batch --zip my-art.zip --out protected.zip \
  --target cat --preset DEFAULT
```

Output ZIP:

```text
protected/<original path>.png
protected/<original path>.png.txt   # ALT tag
shadekit-report.txt                 # OK/FAIL per image, concept, target
```

Non-images are ignored, path traversal is rejected, and one bad image does not
stop the batch. The Colab UI has the same feature under the **Bulk ZIP** tab,
with an `Images` progress bar and elapsed timer.

## Presets

| Level | LPIPS | lr |
|---|---:|---:|
| LOW | 0.035 | 0.03 |
| DEFAULT | 0.07 | 0.10 |
| HIGH | 0.12 | 0.20 |

| Render quality | eot | steps | penalty |
|---:|---:|---:|---:|
| 0 | 1 | 100 | 1000 |
| 1 | 2 | 150 | 500 |
| 2 | 3 | 300 | 500 |
| 3 | 6 | 500 | 800 |

`HIGH` adds 200 steps. The fresh-app default is `DEFAULT` + quality 0:
100 steps, eot 1, penalty 1000.

### Glaze 2.2 presets

| Level | LPIPS | lr |
|---|---:|---:|
| LOW | 0.012 | 0.01 |
| DEFAULT | 0.022 | 0.01 |
| HIGH | 0.070 | 0.03 |

| Render quality | eot | steps |
|---:|---:|---:|
| 0 | 1 | 80 |
| 1 | 1 | 150 |
| 2 | 2 | 150 |
| 3 | 2 | 300 |

`HIGH` adds 50 steps. The Glaze GUI default is `DEFAULT` + quality 1:
150 steps, eot 1, LPIPS .022. Glaze research uses Adam/500/LPIPS .05 instead.

## Assets

`shadekit` can use a local folder instead of downloading models:

```bash
shadekit assets install --zip my-assets.zip --dest assets
shadekit assets list --dest assets
shadekit shade my-art.png --target cat --assets assets \
  --lpips-checkpoint assets/lpips_fn.p
```

Only known model files and `base/` directories are copied; executables and DLLs
are skipped.

A manifest download is also supported:

```bash
shadekit assets download --manifest my-manifest.json --dest assets
```

You supply the manifest. The repository intentionally does not ship links to
proprietary Nightshade assets.

### BYOK

If you have the Fernet key for a `full_asset3.p` you are allowed to use:

```bash
export SHADEKIT_ASSET_KEY='...'
shadekit assets decrypt --asset assets/full_asset3.p --out assets/full_asset3.json
shadekit shade my-art.png --auto --target-table assets/full_asset3.json
```

or `--key-file`. The key is never logged or written. Unpickling is restricted to
basic values plus NumPy array reconstruction, but it is still a pickle — only
use files you trust.

## Tests

```bash
python -m unittest discover -s shadekit/tests -v
```

The tests use fake VAE/LPIPS/scheduler objects so they run on CPU without
SD-1.5. There are 41 tests covering shapes, target-latent caching, EOT batching,
mask fallbacks, EXIF/ALT, Nightshade and Glaze presets, Adam, the Glaze app
round-trip budget, both Glaze pipeline branches, the CLIP rank rule, 178×512
embeddings, and asset ingest.

What the tests do **not** cover: real CUDA kernels, real SD weights, actual
Colab ipywidgets behaviour, or end-to-end poison effectiveness.

## Limitations and known gaps

- **Glaze research is approximate.** The paper uses 1,119 candidate styles and a
  50–75 percentile centroid rule. `shadekit` uses 16 built-in style prompts plus
  CLIP ranking, or your explicit target. The paper does not publish Adam’s exact
  learning rate; `.01` is a starting point.
- **Glaze app is clean-room.** It follows the recovered 2.2 objective, presets,
  EOT geometry, noise timestep, LPIPS clamp and sign-PGD update, but it is not a
  byte-identical port. Default LPIPS is VGG16; the app’s exact pickled
  `lpips_fn.p` is opt-in via `--lpips-checkpoint`.
- **Exact app assets are not bundled.** No `full_asset2.p`, no `base2` snapshot,
  no app `lpips_fn.p`. Use `--assets` / `--lpips-checkpoint` with files you are
  allowed to use.
- **No real GPU test yet.** The T4/P100 path, VRAM use, and Colab widget runtime
  are unverified. The tests are CPU fakes.
- **No per-step UI progress.** The Colab UI shows elapsed/total time; it does
  not yet render the app’s `glazetp` progress.
- **Output naming is not app-identical.** The app writes
  `-protected-intensity-<LEVEL>-V2`; `shadekit` writes the path you give it.
  EXIF is preserved, but ALT is not invented for Glaze app/research.
- **No effectiveness benchmark.** “Effective” requires fine-tune + attack
  experiments, not just a successful forward pass.
- TorchTPU/v5e support is new and not yet exercised end-to-end on real TPU
  hardware. Op coverage, first-call compilation time, and memory use need
  testing.
- This is a research/educational tool. Use it on images you own or are allowed
  to modify, and check the law and platform terms where you live.

## Citation

```bibtex
@inproceedings{shan2024nightshade,
  title={Nightshade: Prompt-Specific Poisoning Attacks on Text-to-Image Generative Models},
  author={Shan, Shawn and Ding, Wenxin and Passananti, Josephine and Wu, Stanley and Zheng, Haitao and Zhao, Ben Y.},
  booktitle={IEEE Symposium on Security and Privacy},
  year={2024}
}
```

Glaze:

```bibtex
@inproceedings{shan2023glaze,
  title={Glaze: Protecting Artists from Style Mimicry by Text-to-Image Models},
  author={Shan, Shawn and Cryan, Jenna and Wenger, Emily and Zheng, Haitao and Hanocka, Rana and Zhao, Ben Y.},
  booktitle={USENIX Security Symposium},
  year={2023}
}
```

## License

MIT. See [LICENSE](LICENSE).
