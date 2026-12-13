from __future__ import annotations

import io
import time
import traceback
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from threading import Thread

from PIL import Image

from . import __version__
from .app_presets import app_config, paper_config
from .config import ShadeConfig


def launch(
    device: str = "cuda",
    dtype: str = "float16",
    asset_dir: str | None = None,
    lpips_checkpoint: str | None = None,
):
    """Build an ipywidgets UI inside a Colab/Jupyter cell.

    Models are loaded lazily on the first run.  The timer counts the shading
    step; model download/load time is shown separately in the status line.
    """
    import ipywidgets as W
    from IPython.display import FileLink, display

    state = {"pipe": None, "vae": None, "lpips": None, "analyzers": None}
    last = {"path": None}

    title = W.HTML(
        f"<h2>shadekit <small>v{__version__}</small></h2>"
        "<div style='color:#666'>Clean-room Nightshade-style image protection. "
        "Use only images you own or are allowed to modify.</div>"
    )
    log_box = W.HTML(
        "<div style='border-left:5px solid #4D6BFE;background:#f4f6ff;"
        "padding:10px 14px;border-radius:6px;margin:8px 0;color:#222'>"
        "<b>Don't panic — these are just logs.</b><br>"
        "On the first run the app downloads Stable Diffusion (~4 GB) and "
        "BLIP/CLIP (~1.6 GB). The progress bars are downloads, not shading.<br>"
        "Warnings about <code>torchao</code>, <code>torch_dtype</code>, "
        "<code>pretrained</code> weights, or an unauthenticated Hugging Face "
        "request are normal and can be ignored.<br>"
        "The shading timer starts only after the models finish loading. "
        "Keep the tab open while it downloads."
        "</div>"
    )
    upload = W.FileUpload(accept="image/*", multiple=False, description="Upload art")
    target = W.Text(value="cat", description="Target concept")
    source = W.Text(value="", description="Source tag (optional)")
    auto = W.Checkbox(value=False, description="Auto source/target")
    label_note = W.HTML(
        "<small><b>Concept</b> is what the image is; <b>Target</b> is what the "
        "poison points to. ALT uses the source tag, falling back to the target."
        "</small>"
    )
    mode = W.Dropdown(options=[("App (PGD, img2img)", "app"), ("Paper (Adam, txt2img)", "paper")], value="app", description="Mode")
    mode_note = W.HTML(
        "<small><b>Paper mode is the quality setting:</b> Adam, 500 steps, "
        "text-only target, no mask. It is the closest to the paper and usually "
        "the strongest poison, but it is the slowest. App mode is faster and "
        "more stealthy. Neither is a guarantee.</small>"
    )
    preset = W.Dropdown(options=["LOW", "DEFAULT", "HIGH"], value="DEFAULT", description="Intensity")
    rq = W.IntSlider(value=0, min=0, max=3, step=1, description="Render quality")
    optimizer = W.Dropdown(options=["pgd", "adam"], value="pgd", description="Optimizer")
    target_mode = W.Dropdown(options=["img2img", "txt2img"], value="img2img", description="Target image")
    steps = W.IntSlider(value=100, min=10, max=700, step=10, description="Steps")
    budget = W.FloatSlider(value=0.07, min=0.01, max=0.20, step=0.01, description="LPIPS budget")
    lr = W.FloatSlider(value=0.1, min=0.0001, max=0.2, step=0.001, description="Learning rate", readout_format=".3f")
    mask = W.Checkbox(value=True, description="Target mask")
    debug = W.Checkbox(value=False, description="Debug logs")
    fast = W.Checkbox(value=False, description="Fast mode (approx.)")
    slicing = W.Checkbox(value=True, description="Memory slicing")
    slicing_help = W.HTML(
        "<small>Memory slicing splits attention/VAE work into chunks: "
        "lower VRAM, slightly slower. It does not change the math or the "
        "objective, only floating-point order. With ~3.8 GB used on a T4, "
        "you can turn it off for speed.</small>"
    )
    run = W.Button(description="Shade my art", button_style="success", icon="paint-brush")
    download = W.Button(description="Download result", disabled=True, icon="download")
    status = W.HTML("Ready.")
    elapsed = W.HTML("Elapsed: 0.0 s")
    total = W.HTML("")
    out = W.Output()
    before = W.Image(width=320)
    after = W.Image(width=320)
    preview = W.HBox([W.VBox([W.HTML("<b>Original</b>"), before]), W.VBox([W.HTML("<b>Protected</b>"), after])])


    zip_upload = W.FileUpload(accept=".zip", multiple=False, description="Upload ZIP")
    bulk_run = W.Button(description="Shade ZIP", button_style="success", icon="file-archive")
    bulk_download = W.Button(description="Download ZIP", disabled=True, icon="download")
    bulk_progress = W.IntProgress(value=0, min=0, max=1, description="Images")
    bulk_count = W.HTML("0 / 0 images")
    bulk_timer = W.HTML("Elapsed: 0.0 s")
    bulk_status = W.HTML("Upload a ZIP of images you own.")
    bulk_out = W.Output()
    bulk_last = {"path": None}

    def apply_app_defaults(*_):
        if mode.value != "app":
            return
        cfg = app_config(preset.value, rq.value)
        steps.value = cfg.steps
        budget.value = cfg.lpips_budget
        lr.value = cfg.lr
        optimizer.value = "pgd"
        target_mode.value = "img2img"
        mask.value = True

    def on_mode(change=None):
        if mode.value == "paper":
            cfg = paper_config()
            steps.value = cfg.steps
            budget.value = cfg.lpips_budget
            lr.value = cfg.lr
            optimizer.value = "adam"
            target_mode.value = "txt2img"
            mask.value = False
            preset.disabled = True
            rq.disabled = True
        else:
            preset.disabled = False
            rq.disabled = False
            apply_app_defaults()

    preset.observe(apply_app_defaults, names="value")
    rq.observe(apply_app_defaults, names="value")
    mode.observe(on_mode, names="value")

    def png_bytes(path):
        buf = io.BytesIO()
        Image.open(path).convert("RGB").save(buf, format="PNG")
        return buf.getvalue()

    def current_upload():
        if not upload.value:
            return None
        if isinstance(upload.value, dict):
            name, info = next(iter(upload.value.items()))
            content = info["content"] if isinstance(info, dict) else info
        else:
            item = upload.value[0]
            name, content = item["name"], item["content"]
        name = Path(name).name or "upload.png"
        dest = Path("uploads")
        dest.mkdir(exist_ok=True)
        path = dest / name
        path.write_bytes(bytes(content))
        return path

    def current_zip():
        if not zip_upload.value:
            return None
        if isinstance(zip_upload.value, dict):
            name, info = next(iter(zip_upload.value.items()))
            content = info["content"] if isinstance(info, dict) else info
        else:
            item = zip_upload.value[0]
            name, content = item["name"], item["content"]
        name = Path(name).name or "art.zip"
        if not name.lower().endswith(".zip"):
            raise ValueError("upload a .zip file")
        dest = Path("uploads")
        dest.mkdir(exist_ok=True)
        path = dest / name
        path.write_bytes(bytes(content))
        return path

    def apply_slicing():
        pipe = state["pipe"]
        if pipe is None:
            return
        try:
            if slicing.value:
                pipe.enable_attention_slicing()
                pipe.enable_vae_slicing()
            else:
                pipe.disable_attention_slicing()
                pipe.disable_vae_slicing()
        except Exception:
            pass

    slicing.observe(lambda change: apply_slicing(), names="value")

    def ensure_models(use_analyzers: bool):
        from .models import load_analyzers, load_models

        if state["pipe"] is None:
            status.value = "Loading SD-1.5 + LPIPS (first run only)…"
            time.sleep(0.05)
            pipe, vae, lpips = load_models(
                device=device,
                dtype=dtype,
                asset_dir=asset_dir,
                lpips_checkpoint=lpips_checkpoint,
                attention_slicing=slicing.value,
                vae_slicing=slicing.value,
            )
            state.update(pipe=pipe, vae=vae, lpips=lpips)
        if use_analyzers and state["analyzers"] is None:
            status.value = "Loading BLIP + CLIP (first run only)…"
            time.sleep(0.05)
            state["analyzers"] = load_analyzers(device=device, asset_dir=asset_dir)

    def build_config():
        if mode.value == "paper":
            cfg = paper_config()
        else:
            cfg = app_config(preset.value, rq.value)
        cfg = replace(
            cfg,
            optimizer=optimizer.value,
            steps=steps.value,
            lpips_budget=budget.value,
            lr=lr.value,
            mask=mask.value,
            target_mode=target_mode.value,
            debug=debug.value,
        )
        if fast.value:
            cfg = replace(
                cfg,
                steps=min(cfg.steps, 150),
                lpips_every=2,
                resize_roundtrip=False,
            )
        return cfg

    def on_run(_):
        from .pipeline import ShadePipeline

        run.disabled = True
        download.disabled = True
        total.value = ""
        with out:
            out.clear_output()
        try:
            path = current_upload()
            if path is None:
                raise ValueError("upload an image first")
            use_auto = bool(auto.value)
            if not use_auto and not target.value.strip():
                raise ValueError("set a target concept, or enable auto")
            ensure_models(use_auto)
            cfg = build_config()
            out_path = Path("outputs") / f"{path.stem}-{mode.value}-{int(time.time())}.png"
            out_path.parent.mkdir(exist_ok=True)
            holder = {}

            def work():
                try:
                    app = ShadePipeline(
                        state["pipe"], state["vae"], state["lpips"], cfg,
                        analyzers=state["analyzers"],
                    )
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        res = app.shade_file(
                            str(path), str(out_path),
                            target=None if use_auto else target.value.strip(),
                            source_concept=source.value.strip() or None,
                            auto=use_auto,
                        )
                    holder["result"] = res
                    holder["log"] = buf.getvalue()
                except Exception:
                    holder["error"] = traceback.format_exc()

            status.value = "Shading…"
            t0 = time.time()
            th = Thread(target=work, daemon=True)
            th.start()
            while th.is_alive():
                elapsed.value = f"Elapsed: <b>{time.time() - t0:.1f} s</b>"
                time.sleep(0.4)
            th.join()
            took = time.time() - t0
            elapsed.value = f"Elapsed: <b>{took:.1f} s</b>"
            total.value = f"Total shading time: <b>{took:.1f} s</b>"

            if "error" in holder:
                status.value = "<span style='color:#c00'><b>Error</b></span>"
                with out:
                    print(holder["error"])
                return

            res = holder["result"]
            before.value = png_bytes(path)
            after.value = out_path.read_bytes()
            last["path"] = out_path
            download.disabled = False
            status.value = (
                f"<span style='color:#080'><b>Done.</b></span> "
                f"Concept: <b>{res.concept or '—'}</b> · Target: <b>{res.target}</b> · "
                f"ALT: <code>{res.alt_text}</code>"
            )
            with out:
                if holder.get("log"):
                    print(holder["log"])
                display(FileLink(str(out_path), result_html_prefix="Download: "))
        except Exception:
            status.value = "<span style='color:#c00'><b>Error</b></span>"
            with out:
                print(traceback.format_exc())
        finally:
            run.disabled = False

    def on_download(_):
        if not last["path"]:
            return
        try:
            from google.colab import files as colab_files

            colab_files.download(str(last["path"]))
        except Exception:
            display(FileLink(str(last["path"])))


    def on_bulk_run(_):
        from .batch import shade_zip
        from .pipeline import ShadePipeline

        bulk_run.disabled = True
        bulk_download.disabled = True
        bulk_progress.value = 0
        bulk_progress.bar_style = "info"
        bulk_count.value = "0 / 0 images"
        bulk_timer.value = "Elapsed: 0.0 s"
        with bulk_out:
            bulk_out.clear_output()
        try:
            zip_path = current_zip()
            if zip_path is None:
                raise ValueError("upload a ZIP first")
            use_auto = bool(auto.value)
            if not use_auto and not target.value.strip():
                raise ValueError("set a target concept, or enable auto")
            ensure_models(use_auto)
            cfg = build_config()
            out_path = Path("outputs") / f"batch-{mode.value}-{int(time.time())}.zip"
            out_path.parent.mkdir(exist_ok=True)
            holder = {}
            progress_state = {"idx": 0, "total": 0, "name": ""}

            def cb(idx, total, name, elapsed_s):
                progress_state.update(idx=idx, total=total, name=name)

            def work():
                try:
                    app = ShadePipeline(
                        state["pipe"], state["vae"], state["lpips"], cfg,
                        analyzers=state["analyzers"],
                    )
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        res = shade_zip(
                            app, str(zip_path), str(out_path),
                            target=None if use_auto else target.value.strip(),
                            auto=use_auto,
                            progress=cb,
                        )
                    holder["result"] = res
                    holder["log"] = buf.getvalue()
                except Exception:
                    holder["error"] = traceback.format_exc()

            bulk_status.value = "Shading ZIP…"
            t0 = time.time()
            th = Thread(target=work, daemon=True)
            th.start()
            while th.is_alive():
                p = progress_state
                if p["total"]:
                    bulk_progress.max = max(1, p["total"])
                    bulk_progress.value = p["idx"]
                    bulk_count.value = f"{p['idx']} / {p['total']} images"
                bulk_timer.value = f"Elapsed: <b>{time.time() - t0:.1f} s</b>"
                time.sleep(0.4)
            th.join()
            took = time.time() - t0
            bulk_timer.value = f"Elapsed: <b>{took:.1f} s</b>"

            if "error" in holder:
                bulk_status.value = "<span style='color:#c00'><b>Error</b></span>"
                with bulk_out:
                    print(holder["error"])
                return

            res = holder["result"]
            bulk_progress.value = res.processed
            bulk_progress.max = max(1, res.total)
            bulk_progress.bar_style = "success" if not res.failed else "warning"
            bulk_count.value = f"{res.processed} / {res.total} images"
            bulk_last["path"] = out_path
            bulk_download.disabled = False
            bulk_status.value = (
                f"<span style='color:#080'><b>Done.</b></span> "
                f"{res.processed}/{res.total} images in <b>{res.seconds:.1f} s</b>"
                + (f" · {len(res.failed)} failed" if res.failed else "")
            )
            with bulk_out:
                print(res.report)
                display(FileLink(str(out_path), result_html_prefix="Download ZIP: "))
        except Exception:
            bulk_status.value = "<span style='color:#c00'><b>Error</b></span>"
            with bulk_out:
                print(traceback.format_exc())
        finally:
            bulk_run.disabled = False

    def on_bulk_download(_):
        if not bulk_last["path"]:
            return
        try:
            from google.colab import files as colab_files

            colab_files.download(str(bulk_last["path"]))
        except Exception:
            display(FileLink(str(bulk_last["path"])))

    bulk_run.on_click(on_bulk_run)
    bulk_download.on_click(on_bulk_download)

    run.on_click(on_run)
    download.on_click(on_download)

    left = W.VBox([upload, target, source, auto, label_note, mode, mode_note, preset, rq, optimizer, target_mode, steps, budget, lr, mask, fast, slicing, slicing_help, debug, run, download])
    right = W.VBox([status, elapsed, total, preview, out])
    single_tab = W.HBox([left, right])
    bulk_tab = W.VBox([zip_upload, bulk_run, bulk_progress, bulk_count, bulk_timer, bulk_status, bulk_download, bulk_out])
    tabs = W.Tab(children=[single_tab, bulk_tab])
    tabs.set_title(0, "Single image")
    tabs.set_title(1, "Bulk ZIP")
    display(title, log_box, tabs)
    on_mode()
