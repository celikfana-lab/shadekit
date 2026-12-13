# Glaze app mode vs Glaze research mode

`shadekit` has two independent Glaze paths. They answer different questions.

## `glaze-app` — what the shipped Glaze 2.2 GUI does

The 2.2 binary contains a full target-style pipeline (BLIP captioning, CLIP
concept selection, `full_asset2.p`, SD img2img), but the production path never
reaches it. The shipped `opt.py` sets:

```python
TARGETED = False
```

and `Core.run_protection_prod` passes `target_params=None`. The GUI download mode
also requests only three resources: the SD-2.1 VAE ZIP, its VAE weights, and
`lpips_fn.p`. The CLIP/BLIP/target-table assets are only requested by the legacy
`nightshade` download mode.

The actual objective is untargeted:

```text
loss = -|| roundtrip(x + delta) - roundtrip(x) ||
```

where `roundtrip` is:

```python
latent = vae.encode(crop).latent_dist.mean * 0.18215
noisy = ddpm.add_noise(latent, noise, t=50)
decoded = vae.decode(noisy / 0.18215).sample
return clamp(decoded, -1, 1)
```

It uses sign-PGD, not Adam. The LPIPS penalty is converted to a gradient,
multiplied by 50, clamped to ±0.01, and added to the latent gradient. The
perturbation is clamped to ±`max_change`.

Recovered presets:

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

`HIGH` adds 50 steps. `eot` is overridden for a square 512×512 image: 1 crop at
512, or 4 corner crops at 256 in low-memory mode.

`shadekit`'s app path is a clean-room reimplementation, not a byte-identical
port. It uses the same objective and presets, but batches/streamlines some host
work and uses the local diffusers VAE/scheduler classes.

## `glaze-research` — the paper's targeted method

The paper (`arXiv:2302.04222`) describes a targeted style cloak:

1. Select a target style `T`, from a candidate style set.
2. Style-transfer the artwork: `Omega(x, T)`.
3. Optimise `delta` so `Phi(x + delta)` matches `Phi(Omega(x, T))`, with an
   LPIPS penalty `max(LPIPS(delta) - p, 0)`.
4. Use Adam for 500 steps; paper `p=0.05`.

`shadekit`'s research path implements this shape with:

- a style prompt → SD-1.5 img2img target (30 steps, strength 0.8),
- VAE-latent L2 matching,
- Adam 500, LPIPS 0.05, no mask,
- optional CLIP-based style auto-selection from a small built-in candidate list.

It is still an approximation. The paper's 1,119-style candidate set and its
50–75 percentile centroid selection are not bundled; the paper does not publish
Adam's exact learning rate. Supply a target style explicitly for reproducible
runs.

## Which one should I use?

- Use `glaze-app` to study or reproduce what the current GUI actually does.
- Use `glaze-research` to study the paper's targeted claim.
- Do not describe `glaze-app` as "the paper's Glaze". It is not.

## Models

- `glaze-app`: SD-2.1 VAE + DDPM scheduler + LPIPS only.
- `glaze-research`: SD-1.5 pipeline (for img2img) + VAE + LPIPS, optionally
  BLIP/CLIP for auto style selection.
