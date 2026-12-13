# TPU v5e with TorchTPU

`shadekit` supports the native PyTorch **TorchTPU** backend (`torch_tpu`).
Use it for the research-style modes:

- `nightshade-paper`
- `glaze-research`

App modes also accept `--device tpu`, but they are not the research methods and
are included only for comparison.

TorchTPU registers a real `"tpu"` device. It does **not** use `torch_xla` or
`xm.mark_step()`.

## Install on the TPU VM

Use a Python 3.11+ environment. TorchTPU currently ships a CPU PyTorch build,
so install it with the CPU index:

```bash
python -m venv .venv
source .venv/bin/activate

pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e '.[models]'
python -c "import nltk; nltk.download('averaged_perceptron_tagger_eng')"
```

Check the backend:

```python
import torch
print(torch.accelerator.is_available())
print(torch.accelerator.device_count())
```

## Run

```bash
shadekit shade art.png \
  --method nightshade-paper \
  --target cat \
  --device tpu \
  --dtype bfloat16
```

Glaze research:

```bash
shadekit shade art.png \
  --method glaze-research \
  --target "an oil painting by Vincent van Gogh" \
  --device tpu \
  --dtype bfloat16
```

Colab/Jupyter widget:

```python
from shadekit.colab_ui import launch
launch(device="tpu", dtype="bfloat16")
```

## Performance notes

- **Turn off Debug logs and See it think.** Any `.item()`, image preview, or
  finite-value check forces a host sync and drains the TPU queue. A single
  debug print per step can dominate the runtime.
- Use `bfloat16`; it is the natural TPU format.
- TorchTPU compiles per input shape. Keep the same image size and settings
  between steps.
- For non-square images, the full-resolution resize round-trip changes tensor
  shapes and can trigger recompilation. Consider `--fast` (which disables it) or
  fixed-size preprocessing for throughput.
- Do not enable XLA-specific flags. TorchTPU handles execution natively.
- TorchTPU may report that the UNet's `scaled_dot_product_attention` cannot use
  its flash path because the head dimension is 160 (SD-1.5's 1280-channel
  level). That is a TorchTPU/model limit, not a setting you can fix from
  `shadekit`; it falls back to a slower attention path.
- For profiling, see Google's XProf/TorchTPU guide:
  https://docs.cloud.google.com/tpu/docs/pytorch-xla-performance-profiling-tpu-vm
  and the TorchTPU profiling page.

## Limitations

- TPU v5e is validated by TorchTPU for native PyTorch, but diffusion pipelines
  are still op-coverage-sensitive. If an op falls back or errors, report the
  traceback rather than assuming the whole pipeline is supported.
- The first call compiles kernels and can be much slower than later steps.
- `See it think` decodes intermediate latents on the host and will reduce TPU
  throughput; use it for inspection only.
- `.grad attribute of a non-leaf Tensor` warnings come from the TorchTPU
  autograd bridge; they are harmless and are filtered on the TPU path. The
  `FLASH_ATTENTION ... Head dimension 160` warning is a real slow-path warning,
  not an error.
