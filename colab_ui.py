from __future__ import annotations

import io
import time
import traceback
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from threading import Thread

from PIL import Image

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
        "<h2>shadekit</h2>"
        "<div style='color:#666'>Clean-room Nightshade-style image protection. "
        "Use only images you own or are allowed to modify.</div>"
    )
    upload = W.FileUpload(accept="image/*", multiple=False, description="Upload art")
    target = W.Text(value="cat", description="Target concept")
    auto = W.Checkbox(value=False, description="Auto source/target")
    mode = W.Dropdown(options=[("App (PGD, img2img)", "app"), ("Paper (Adam, txt2img)", "paper")], value="app", description="Mode")
    preset = W.Dropdown(options=["LOW", "DEFAULT", "HIGH"], value="DEFAULT", description="Intensity")
    rq = W.IntSlider(value=0, min=0, max=3, step=1, description="Render quality")
    optimizer = W.Dropdown(options=["pgd", "adam"], value="pgd", description="Optimizer")
    target_mode = W.Dropdown(options=["img2img", "txt2img"], value="img2img", description="Target image")
    steps = W.IntSlider(value=100, min=10, max=700, step=10, description="Steps")
    budget = W.FloatSlider(value=0.07, min=0.01, max=0.20, step=0.01, description="LPIPS budget")
    mask = W.Checkbox(value=True, description="Target mask")
    run = W.Button(description="Shade my art", button_style="success", icon="paint-brush")
    download = W.Button(description="Download result", disabled=True, icon="download")
    status = W.HTML("Ready.")
    elapsed = W.HTML("Elapsed: 0.0 s")
    total = W.HTML("")
    out = W.Output()
    before = W.Image(width=320)
    after = W.Image(width=320)
    preview = W.HBox([W.VBox([W.HTML("<b>Original</b>"), before]), W.VBox([W.HTML("<b>Protected</b>"), after])])

    def apply_app_defaults(*_):
        if mode.value != "app":
            return
        cfg = app_config(preset.value, rq.value)
        steps.value = cfg.steps
        budget.value = cfg.lpips_budget
        optimizer.value = "pgd"
        target_mode.value = "img2img"
        mask.value = True

    def on_mode(change=None):
        if mode.value == "paper":
            cfg = paper_config()
            steps.value = cfg.steps
            budget.value = cfg.lpips_budget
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
        return replace(
            cfg,
            optimizer=optimizer.value,
            steps=steps.value,
            lpips_budget=budget.value,
            mask=mask.value,
            target_mode=target_mode.value,
        )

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
                f"Concept: <b>{res.concept}</b> · Target: <b>{res.target}</b> · "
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

    run.on_click(on_run)
    download.on_click(on_download)

    left = W.VBox([upload, target, auto, mode, preset, rq, optimizer, target_mode, steps, budget, mask, run, download])
    right = W.VBox([status, elapsed, total, preview, out])
    display(title, W.HBox([left, right]))
    on_mode()
