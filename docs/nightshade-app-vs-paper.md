# Nightshade app vs. the paper — high-level notes

These are redacted notes from a static analysis of a shipped Windows
Nightshade build, kept for comparison with the clean-room `shadekit`
implementation. The decompiled source, proprietary assets, target table, and
asset key are **not** published here.

Target:

```
Nightshade.exe
sha256 07723b4c5890b9cd948551055e5256b58f148839d061639dec0d48367c6cd6f9
```

## Build

- PyInstaller executable, Python 3.11, x86-64
- Advertised by the UI as Nightshade 1.1
- SD-1.5 runtime, PyQt6 GUI
- Uses a Glaze-derived desktop codebase (class names, assets, update URL)
- No Authenticode certificate table

## What the app does differently from the paper

| Area | Paper | App |
|---|---|---|
| Source concept | user-chosen | BLIP caption + NLTK + CLIP |
| Target concept | user-chosen, same category | CLIP-neighbour ranking, optional lookup table |
| Target image | text-only anchor | SD-1.5 img2img from the source, strength 0.8 |
| Optimizer | Adam, 500 steps | PGD, 100–700 steps |
| Mask | none | target-difference mask |
| Resolution | 512×512 crops | 512 short side + full-res compositing |
| Interface | CLI | PyQt6 GUI, batch |

The app’s presets match the shipped UI:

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

`HIGH` adds 200 steps. The fresh GUI state is DEFAULT + quality 0: 100 steps,
eot 1, penalty 1000.

## Target selection

The app can load an encrypted target table containing:

- target concepts
- CLIP text embeddings
- a source→target mapping

`shadekit` does **not** bundle or derive that table. It supports an optional
user-supplied table via BYOK; otherwise it uses its own candidate list and the
same rank-5–10 CLIP-neighbour rule.

The app’s table is large and conceptually noisy; its targets are not the
paper’s same-category destinations. The exact contents are not reproduced here.

## Security observations

- The app downloads models over HTTP and validates only MD5.
- `torch.load` is patched globally to `weights_only=False`, so a tampered
  checkpoint is code execution.
- The target table is Fernet-encrypted with a key shipped inside the binary.
  That is obfuscation, not protection; the key is not published here.
- No telemetry or image upload was found; network calls are the update check
  and model downloads.

## License

The shipped software’s EULA prohibits modification, translation, decompilation,
and reverse engineering. These notes are provided for interoperability and
security research; they are not a license to the app, its models, or its
assets. Do not redistribute proprietary assets.

## Relationship to `shadekit`

`shadekit` is a clean-room implementation of the published method. It is not
affiliated with the University of Chicago and does not include the app’s code
or data.

## Paper mode

`nightshade-paper` is the paper's per-image objective with N_p=1:

- destination concept from the same object/style category (or explicit `--target`)
- one text-only anchor, prompt `a photo of {A}` / `a painting in style of {A}`
- 512×512 center crop
- `F` = VAE encoder latent mean
- Adam 500, squared latent L2, LPIPS `p=0.07` penalty
- no target mask, no full-resolution round-trip, no per-pixel L∞ clamp

The `shadekit paper` command (and the UI's Bulk ZIP tab) runs Algorithm 1 over
a dataset: CLIP-rank prompts, sample N_p from the top pool, generate N_p
anchors, and pair one anchor per image.

The reference release from the authors uses an L∞ budget and sign-PGD instead
of the paper's LPIPS + Adam. This implementation follows the paper. The paper
does not publish Adam's learning rate or the penalty weight; those remain
explicit assumptions.
