from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .app_presets import app_config, paper_config
from .config import ShadeConfig


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="shadekit")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download a few test images from Danbooru")
    f.add_argument("--tags", required=True)
    f.add_argument("--limit", type=int, default=3)
    f.add_argument("--out", default="test-images")
    f.add_argument("--user-agent", required=True)
    f.add_argument("--base-url", default="https://danbooru.donmai.us")

    a = sub.add_parser("assets", help="install model assets from a ZIP or manifest")
    asub = a.add_subparsers(dest="assets_cmd", required=True)
    ai = asub.add_parser("install", help="copy known assets out of a ZIP")
    ai.add_argument("--zip", required=True)
    ai.add_argument("--dest", default="assets")
    ai.add_argument("--no-verify", action="store_true")
    ad = asub.add_parser("download", help="download a JSON manifest")
    ad.add_argument("--manifest", required=True)
    ad.add_argument("--dest", default="assets")
    ad.add_argument("--allow-http", action="store_true")
    al = asub.add_parser("list", help="list installed assets")
    al.add_argument("--dest", default="assets")
    ax = asub.add_parser("decrypt", help="BYOK: decrypt full_asset3.p to JSON")
    ax.add_argument("--asset", required=True)
    ax.add_argument("--out", required=True)
    ax.add_argument("--dest", default="assets")
    ax.add_argument("--key-file", default=None)
    ax.add_argument("--key-env", default="SHADEKIT_ASSET_KEY")

    b = sub.add_parser("batch", help="protect every image in a ZIP")
    b.add_argument("--zip", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--target", default=None)
    b.add_argument("--auto", action="store_true")
    b.add_argument("--mode", choices=["app", "paper"], default="app")
    b.add_argument("--preset", choices=["LOW", "DEFAULT", "HIGH"], default=None)
    b.add_argument("--render-quality", type=int, default=0, choices=[0, 1, 2, 3])
    b.add_argument("--optimizer", choices=["pgd", "adam"], default=None)
    b.add_argument("--steps", type=int, default=None)
    b.add_argument("--device", default="cuda")
    b.add_argument("--dtype", default="float16")
    b.add_argument("--assets", default=None)
    b.add_argument("--lpips-checkpoint", default=None)
    b.add_argument("--debug", action="store_true")
    b.add_argument("--fast", action="store_true")
    b.add_argument("--no-slicing", action="store_true")

    s = sub.add_parser("shade", help="protect one image")
    s.add_argument("image")
    s.add_argument("--target", default=None, help="target concept, e.g. cat")
    s.add_argument("--source-concept", default=None, help="override auto-detected source tag")
    s.add_argument("--auto", action="store_true", help="auto-detect source/target if --target is omitted")
    s.add_argument("--out", default=None)
    s.add_argument("--mode", choices=["app", "paper"], default="app")
    s.add_argument("--preset", choices=["LOW", "DEFAULT", "HIGH"], default=None)
    s.add_argument("--render-quality", type=int, default=0, choices=[0, 1, 2, 3])
    s.add_argument("--optimizer", choices=["pgd", "adam"], default=None)
    s.add_argument("--steps", type=int, default=None)
    s.add_argument("--budget", type=float, default=None)
    s.add_argument("--lr", type=float, default=None)
    s.add_argument("--eot", type=int, default=None)
    s.add_argument("--device", default="cuda")
    s.add_argument("--dtype", default="float16")
    s.add_argument("--style", action="store_true")
    s.add_argument("--target-mode", default="img2img", choices=["img2img", "txt2img"])
    s.add_argument("--no-mask", action="store_true", help="disable the target-difference mask")
    s.add_argument("--lpips-checkpoint", default=None, help="path to a trusted lpips_fn.p-style checkpoint")
    s.add_argument("--target-table", default=None, help="optional JSON target table (concepts + precompute_mapping)")
    s.add_argument("--model", default="runwayml/stable-diffusion-v1-5")
    s.add_argument("--assets", default=None, help="local asset dir containing base/base")
    s.add_argument("--log-every", type=int, default=0)
    s.add_argument("--debug", action="store_true")
    s.add_argument("--fast", action="store_true")
    s.add_argument("--no-slicing", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.cmd == "assets":
        from .assets import AssetStore

        store = AssetStore(args.dest)
        if args.assets_cmd == "install":
            paths = store.install_zip(args.zip, verify=not args.no_verify)
            print(f"installed {len(paths)} file(s) under {store.root}")
            return 0
        if args.assets_cmd == "download":
            paths = store.download_manifest(args.manifest, allow_http=args.allow_http)
            print(f"downloaded {len(paths)} file(s) under {store.root}")
            return 0
        if args.assets_cmd == "list":
            for name, size in store.list():
                print(f"{size:>12d}  {name}")
            return 0
        if args.assets_cmd == "decrypt":
            from .targets import TargetTable

            if args.key_file:
                key = Path(args.key_file).read_text().strip()
            else:
                import os

                key = os.environ.get(args.key_env)
            if not key:
                raise SystemExit(f"supply --key-file or set {args.key_env}")
            table = TargetTable.from_full_asset(args.asset, key)
            out = Path(args.out)
            payload = {
                "target_concepts": table.concepts,
                "precompute_mapping": table.mapping,
            }
            if table.embeddings is not None:
                payload["target_concepts_embs"] = table.embeddings.tolist()
            out.write_text(json.dumps(payload, indent=2))
            print(f"wrote {out} ({len(table.concepts)} concepts, {len(table.mapping)} mappings)")
            return 0

    if args.cmd == "fetch":
        from .danbooru import DanbooruClient

        client = DanbooruClient(args.user_agent, base_url=args.base_url)
        paths = client.fetch(args.tags, args.out, limit=args.limit)
        for path in paths:
            print(path)
        return 0 if paths else 1

    if args.cmd == "batch":
        from .batch import shade_zip
        from .models import load_analyzers, load_models
        from .pipeline import ShadePipeline

        if args.target is None and not args.auto:
            raise SystemExit("provide --target, or --auto")
        if args.mode == "paper" and args.preset:
            raise SystemExit("--preset is app-mode only")
        if args.mode == "paper":
            cfg = paper_config()
        elif args.preset:
            cfg = app_config(args.preset, args.render_quality)
        else:
            cfg = ShadeConfig()
        if args.steps is not None:
            cfg = replace(cfg, steps=args.steps)
        if args.optimizer is not None:
            cfg = replace(cfg, optimizer=args.optimizer)
        if args.debug:
            cfg = replace(cfg, debug=True)
        if args.fast:
            cfg = replace(cfg, steps=min(cfg.steps, 150), lpips_every=2, resize_roundtrip=False)

        pipe, vae, lpips_fn = load_models(
            device=args.device, dtype=args.dtype,
            lpips_checkpoint=args.lpips_checkpoint, asset_dir=args.assets,
            attention_slicing=not args.no_slicing, vae_slicing=not args.no_slicing,
        )
        analyzers = load_analyzers(args.device, asset_dir=args.assets) if args.auto else None
        app = ShadePipeline(pipe, vae, lpips_fn, cfg, analyzers=analyzers)
        last = {"n": 0}
        def progress(idx, total, name, elapsed):
            if total:
                print(f"[{idx}/{total}] {name} ({elapsed:.1f}s)", flush=True)
        result = shade_zip(app, args.zip, args.out, target=args.target, auto=args.auto, progress=progress)
        print(f"wrote {result.zip_path}: {result.processed}/{result.total} images in {result.seconds:.1f}s")
        if result.failed:
            print(f"{len(result.failed)} failed; see shadekit-report.txt in the ZIP")
        return 0

    if args.cmd == "shade":
        from .models import load_analyzers, load_models
        from .pipeline import ShadePipeline
        from .targets import TargetTable

        if args.target is None and not (args.auto or args.source_concept):
            raise SystemExit("provide --target, or --auto to detect it")

        if args.mode == "paper" and args.preset:
            raise SystemExit("--preset is app-mode only; drop it for --mode paper")
        if args.mode == "paper":
            cfg = paper_config()
        elif args.preset:
            cfg = app_config(args.preset, args.render_quality)
        else:
            cfg = ShadeConfig()
        if args.steps is not None:
            cfg = replace(cfg, steps=args.steps)
        if args.budget is not None:
            cfg = replace(cfg, lpips_budget=args.budget)
        if args.lr is not None:
            cfg = replace(cfg, lr=args.lr)
        if args.eot is not None:
            cfg = replace(cfg, eot=args.eot)
        if args.optimizer is not None:
            cfg = replace(cfg, optimizer=args.optimizer)
        cfg = replace(cfg, target_mode=args.target_mode, mask=not args.no_mask, log_every=args.log_every)
        if args.debug:
            cfg = replace(cfg, debug=True)
        pipe, vae, lpips_fn = load_models(
            args.model,
            device=args.device,
            dtype=args.dtype,
            lpips_checkpoint=args.lpips_checkpoint,
            asset_dir=args.assets,
            attention_slicing=not args.no_slicing,
            vae_slicing=not args.no_slicing,
        )
        analyzers = load_analyzers(args.device, asset_dir=args.assets) if args.auto or args.target is None else None
        table = TargetTable.from_json(args.target_table) if args.target_table else None
        app = ShadePipeline(pipe, vae, lpips_fn, cfg, analyzers=analyzers, target_table=table)
        dest = Path(args.out) if args.out else Path(args.image).with_name(Path(args.image).stem + "-protected.png")
        result = app.shade_file(
            args.image,
            str(dest),
            target=args.target,
            style=args.style,
            source_concept=args.source_concept,
            steps=args.steps,
        )
        print(dest)
        print(result.alt_text)
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
