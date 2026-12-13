from __future__ import annotations

from typing import Any

import warnings

import torch


def is_tpu(device: Any) -> bool:
    return str(device).lower().startswith("tpu")


def tpu_available() -> bool:
    try:
        import torch_tpu  # noqa: F401
        return True
    except Exception:
        # TorchTPU normally autoloads through `import torch`; this fallback
        # also handles TORCH_DEVICE_BACKEND_AUTOLOAD=0 when explicitly imported.
        try:
            return bool(torch.accelerator.is_available())
        except Exception:
            return False


def patch_group_norm() -> None:
    """Make nn.GroupNorm accept TorchTPU's channels-last activations.

    TorchTPU can hand a [N, C, H, W] tensor with channels-last strides to
    group_norm; the native op then tries to view it as [N, groups, -1] and
    raises.  A contiguous NCHW copy before the op is cheap compared with the
    VAE and avoids the crash.
    """
    import torch.nn.functional as F

    current = F.group_norm
    if getattr(current, "_shadekit_tpu_patch", False):
        return
    original = current

    def group_norm(input, num_groups, weight=None, bias=None, eps=1e-5):
        return original(input.contiguous(), num_groups, weight, bias, eps)

    group_norm._shadekit_tpu_patch = True
    F.group_norm = group_norm


def resolve_device(device: Any):
    """Resolve 'tpu', 'v5e', etc. to the native TorchTPU device.

    TorchTPU registers the standard ``"tpu"`` device when torch is imported.
    There is no torch_xla / xm.mark_step requirement with this backend.
    """
    name = str(device).lower()
    if name in {"tpu", "tpu-v5e", "v5e"}:
        try:
            import torch_tpu  # noqa: F401
        except Exception as exc:
            raise RuntimeError(
                "TorchTPU is not installed. Install torch_tpu on the TPU VM, e.g. "
                "pip install torch_tpu --extra-index-url https://download.pytorch.org/whl/cpu"
            ) from exc
        # TorchTPU's autograd bridge warns when it inspects a non-leaf tensor.
        # It is noisy but harmless for this VAE/LPIPS loop.
        warnings.filterwarnings(
            "ignore",
            message=r"The \.grad attribute of a Tensor that is not a leaf Tensor",
        )
        patch_group_norm()
        return torch.device("tpu")
    return device


def make_generator(device: Any, seed: int):
    """TPU has no CUDA-style Generator; fall back to global seeding."""
    if is_tpu(device):
        torch.manual_seed(int(seed))
        return None
    return torch.Generator(device=device).manual_seed(int(seed))


def optimizer_step(optimizer) -> None:
    optimizer.step()
