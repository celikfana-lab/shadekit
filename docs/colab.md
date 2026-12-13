# shadekit on Colab — full install and usage guide

This is the step-by-step guide for running the **T4 GPU** version of the
Colab GUI. For TPU v5e, use [tpu-v5e.md](tpu-v5e.md) instead.

## 1. Start a GPU runtime

In Colab:

```text
Runtime → Change runtime type → T4 GPU → Save
```

Do **not** install `torch_tpu` in a T4 session. It replaces PyTorch with the
CPU/TPU build and will break the CUDA runtime.

## 2. Install

Run this as one Colab cell:

```python
!git clone https://github.com/celikfana-lab/shadekit 2>/dev/null || true
%cd /content/shadekit
!git pull --ff-only

!pip install -q -e .
!pip install -q diffusers transformers accelerate lpips nltk timm cryptography ipywidgets
!python -c "import nltk; nltk.download('averaged_perceptron_tagger_eng', quiet=True)"
```

Then **restart the runtime**:

```text
Runtime → Restart runtime
```

This is important after `pip install`; otherwise Colab can keep the old
`shadekit`/`torch` modules in memory.

## 3. Launch the GUI

After the restart, run:

```python
%cd /content/shadekit

import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

from shadekit.colab_ui import launch
launch(device="cuda", dtype="float16")
```

Expected: `True` and `Tesla T4`.

## 4. Use Easy mode

The UI starts in **Easy mode (research only)**:

1. **Upload art**
2. **What is it?** — type a plain description, e.g. `anime portrait`, `cat`,
   `landscape`
3. **Goal**
   - *Protect my art style* — Glaze research
   - *Protect against a copied concept* — Nightshade paper
4. **Strength** — Quick / Balanced / Stronger
5. Click **Protect my art**

Easy mode chooses the technical settings and shows the random target concept
or style with an explanation.

### Single image

The right side shows Original / Protected, elapsed time, and a download link.
The settings panel is on the left.

### Bulk ZIP

Open the **Bulk ZIP / Paper dataset** tab. The same Easy/Advanced settings
panel stays visible. Upload a ZIP of images, click **Protect ZIP**, and download
the result.

For the ordinary methods the ZIP contains:

```text
protected/<original path>
protected/<original path>.txt   # ALT when available
shadekit-report.txt
```

For **Nightshade paper** the ZIP contains the full Algorithm 1 output:

```text
poison/<index>_<name>.png        # 512x512 poison image
poison/<index>_<name>.txt        # the source prompt paired with it
anchors/<index>.png              # destination-concept anchor
paper-report.txt                 # C, A, N_p, ranks, failures
```

In Advanced mode with **Nightshade paper** selected:

- **Concept** is the source concept C (e.g. `dog`); required for the paper
dataset.
- **Target concept** is the destination A. Leave it blank to pick a random
same-category concept, as the paper does; or set it explicitly.
- **Paper N_p** is the number of poison pairs/anchors. The paper uses 100;
N_p is capped by the number of images in the ZIP.
- **Art-style concepts** switches C/A to the style list and uses the paper's
"a painting in style of ..." anchor prompt.
- Single-image mode runs the same objective with N_p=1; only the ZIP tab runs
the full N_p construction.

## 5. Advanced mode

Uncheck **Easy mode** to expose:

- method / app-vs-research selector
- intensity and render quality
- optimizer, target mode, steps, LPIPS budget, learning rate
- target mask, fast mode, memory slicing, debug
- target variation

App modes are provided for comparison and show a red warning: they reproduce
the official installers, not the research methods.

## 6. Speed and memory

- Use **See it think** only for inspection; it decodes previews and slows runs.
- Keep **Debug logs** off for speed.
- If you run out of memory, keep **Memory slicing** on and lower render quality.
- Glaze app mode uses only the SD-2.1 VAE and is much lighter than Nightshade.
- Research modes load SD-1.5; the first run downloads several GB.

Approximate T4 timings for one image:

| Run | Low | Mid | High |
|---|---:|---:|---:|
| Glaze | 30–40 s | 70–80 s | 190–210 s |
| Nightshade (one image, N_p=1) | 40–50 s | 80–90 s | 190–220 s |
| Nightshade paper dataset (N_p=100) | — | — | tens of minutes |

These are not a controlled comparison with the official desktop apps. The
official Nightshade app’s own UI advertises roughly 30 / 70 / 120 / 180 minutes
depending on render quality. The official apps are closed, app-specific
recipes; the Research modes follow the papers instead.

## 7. Troubleshooting

### `No module named shadekit`

Run install from `/content/shadekit`:

```python
%cd /content/shadekit
!pip install -q -e .
```

Then restart the runtime.

### Old code after `git pull`

Restart the runtime. Python caches imported modules.

### CUDA out of memory

- Turn **Memory slicing** on.
- Use render quality 0 or fewer steps.
- Close other Colab notebooks using the same GPU.

### `torch.cuda.is_available()` is False

You are not on a GPU runtime. Switch to **T4 GPU**, then restart.

### `optimisation diverged (non-finite loss)`

Lower the learning rate and retry. On T4 fp16, the optimizer now keeps a
float32 master perturbation; if it still happens, use `--fast` or fewer steps.

### First run is slow

The first run downloads models and compiles kernels. Later runs are faster.
Use **Quick test** before a full 500-step research run.

## 8. Related docs

- [Glaze app vs Glaze research](glaze-app-vs-research.md)
- [Nightshade app vs paper](nightshade-app-vs-paper.md)
- [TPU v5e with TorchTPU](tpu-v5e.md)
