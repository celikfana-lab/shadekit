from __future__ import annotations

import io
import queue
import random
import time
import traceback
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from threading import Thread

from PIL import Image

from . import __version__
from .app_presets import app_config, paper_config
from .glaze_presets import glaze_app_config, glaze_research_config
from .paper_core import PAPER_OBJECT_CONCEPTS, PAPER_STYLE_CONCEPTS, is_style_concept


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

    display(W.HTML(
        "<style>"
        ".jupyter-widgets .widget-label, .jupyter-widgets .widget-label-basic, "
        ".widget-label, .widget-label-basic, label.widget-label { color: #ffffff !important; }"
        ".widget-readout { color: #ffffff !important; }"
        ".widget-html-content { color: #ffffff; }"
        ".p-TabBar-tabLabel { color: #ffffff !important; }"
        "</style>"
    ))

    state = {"pipe": None, "vae": None, "lpips": None, "analyzers": None, "scheduler": None, "kind": None}
    events: queue.Queue = queue.Queue()
    last = {"path": None}

    title = W.HTML(
        f"<h2>shadekit <small>v{__version__}</small></h2>"
        "<div style='color:#666'>Clean-room Nightshade- and Glaze-style image "
        "protection. Use only images you own or are allowed to modify.</div>"
    )
    log_box = W.HTML(
        "<div style='border-left:5px solid #4D6BFE;background:#f4f6ff;"
        "padding:10px 14px;border-radius:6px;margin:8px 0;color:#222'>"
        "<b>Don't panic — these are just logs.</b><br>"
        "First run downloads models. Glaze app mode needs only the SD-2.1 VAE "
        "(under 1 GB); Nightshade and Glaze research load SD-1.5 (~4 GB). "
        "Auto target selection adds BLIP/CLIP (~1.6 GB). The progress bars are "
        "downloads, not shading.<br>"
        "Warnings about <code>torchao</code>, <code>torch_dtype</code>, "
        "<code>pretrained</code> weights, or an unauthenticated Hugging Face "
        "request are normal and can be ignored.<br>"
        "The shading timer starts only after the models finish loading. "
        "Keep the tab open while it downloads."
        "</div>"
    )
    easy_mode = W.Checkbox(value=True, description="Easy mode (research only)")
    easy_help = W.HTML(
        "<div style='background:#eef7ee;border-left:5px solid #2e8b57;padding:10px 12px;"
        "border-radius:6px;color:#163b24;margin:8px 0'>"
        "<b>No settings to learn.</b><br>"
        "1. Upload your artwork.<br>"
        "2. Tell us what it is, in your own words.<br>"
        "3. Choose what you want to protect.<br>"
        "4. Pick how much time to spend.<br>"
        "5. Click <b>Protect my art</b>.<br>"
        "Easy mode uses only the research methods; the official-app recipes "
        "are available in Advanced mode."
        "</div>"
    )
    goal = W.Dropdown(
        options=[
            ("Protect my art style (recommended)", "glaze-research"),
            ("Protect against a copied concept", "nightshade-paper"),
        ],
        value="glaze-research",
        description="Goal",
    )
    easy_strength = W.Dropdown(
        options=[("Quick test (fastest)", "quick"), ("Balanced (recommended)", "balanced"), ("Stronger (slowest)", "strong")],
        value="balanced",
        description="Strength",
    )
    easy_plan = W.HTML("")
    speed_note = W.HTML(
        "<details style='margin:8px 0;color:#eee'>"
        "<summary style='cursor:pointer;color:#fff'><b>Why this is better than the official app</b></summary>"
        "<div style='margin-top:8px;padding:10px 12px;background:#20242b;"
        "border-left:4px solid #4d6bfe;border-radius:6px;color:#eee;line-height:1.4'>"
        "<b>Faster:</b> the official apps are full desktop programs. They load a "
        "GUI, extra target/style machinery, CLIP/BLIP and other models even when "
        "that work is not needed. This tool loads only what the chosen research "
        "path needs, reuses cached work, and runs on the Colab GPU without "
        "PyInstaller/PyQt/Windows overhead.<br><br>"
        "<b>Better:</b> the Research modes are the better implementation because "
        "they follow the published methods instead of the app shortcuts. The official Glaze "
        "2.2 app is untargeted and does not run its target-style code. "
        "Nightshade's app also uses a different, app-specific recipe. Research "
        "mode runs the documented recipe without silently cutting those corners. "
        "It is much faster than the official app's 30–180 minute estimates.<br><br>"
        "<b>Best implementation, not a universal guarantee:</b> protection still "
        "depends on the image and model, so measure your own results."
        "<hr style='border-color:#3a3f48'>"
        "<b>T4 benchmark, one image (this tool):</b>"
        "<table style='width:100%;font-size:11px;border-collapse:collapse;color:#eee'>"
        "<tr><th align='left'>Run</th><th>Low</th><th>Mid</th><th>High</th></tr>"
        "<tr><td>Glaze</td><td align='center'>30–40 s</td><td align='center'>70–80 s</td><td align='center'>190–210 s</td></tr>"
        "<tr><td>Nightshade</td><td align='center'>40–50 s</td><td align='center'>80–90 s</td><td align='center'>190–220 s</td></tr>"
        "</table>"
        "<div style='font-size:11px;margin-top:6px'>"
        "The official Nightshade app’s own UI advertises roughly "
        "<b>30 / 70 / 120 / 180 minutes</b>. It is a closed, app-specific recipe, "
        "not the paper; the Research mode here follows the research method "
        "without those app shortcuts and is much faster on a T4."
        "</div>"
        "</div></details>"
    )

    upload = W.FileUpload(accept="image/*", multiple=False, description="Upload art")
    easy_art = W.Text(
        value="",
        description="What is it?",
        placeholder="e.g. anime portrait, cat, landscape, oil painting",
    )
    target = W.Text(value="cat", description="Target concept")
    source = W.Text(value="", description="Source tag (optional)")
    auto = W.Checkbox(value=False, description="Auto source/target")
    label_note = W.HTML(
        "<small><b>Concept</b> is what the image is; <b>Target</b> is what the "
        "poison points to. ALT uses the source tag, falling back to the target."
        "</small>"
    )
    method = W.Dropdown(
        options=[
            ("Glaze 2.2 app (untargeted, exact-ish)", "glaze-app"),
            ("Glaze research (targeted style, Adam)", "glaze-research"),
            ("Nightshade app (PGD, img2img)", "nightshade-app"),
            ("Nightshade paper (Adam, squared L2)", "nightshade-paper"),
        ],
        value="glaze-research",
        description="Method",
    )
    method_note = W.HTML(
        "<small><b>Glaze 2.2 app</b> is the reverse-engineered shipping path: "
        "untargeted VAE/diffusion round-trip, sign-PGD, no style target, no "
        "mask. <b>Glaze research</b> is the paper-style targeted version: "
        "style-transfer target + Adam 500. <b>Nightshade paper</b> runs the "
        "paper objective on one image (N_p=1); its Bulk ZIP tab runs the full "
        "N_p-anchor Algorithm 1. None is a guarantee.</small>"
    )
    app_warning = W.HTML(
        "<div style='border:2px solid #c00;background:#fff0f0;color:#700;"
        "padding:12px 14px;border-radius:8px;margin:10px 0;line-height:1.35'>"
        "<b style='font-size:1.05em'>⚠️ App mode is not the research method</b><br><br>"
        "The <b>App</b> options reproduce what the official installers do — "
        "they are <b>not</b> the methods described in the papers. For the "
        "research, the App options are a much worse choice, and Glaze App is "
        "effectively broken as an implementation of the paper: it ignores the "
        "target style and just applies a generic protective texture.<br><br>"
        "The official apps are closed products, not improved versions of the "
        "research. They use different recipes, different defaults, and in "
        "Glaze's case much of the published target-style machinery is "
        "disabled.<br><br>"
        "<b>For artists:</b> choose <b>Research</b> if you want the published "
        "method. Choose <b>App</b> only if you specifically want to see what "
        "the installer does. App mode is mainly for comparison — not for best "
        "protection."
        "</div>",
        layout=W.Layout(display="none"),
    )
    paper_n = W.IntSlider(
        value=100, min=1, max=300, step=1, description="Paper N_p",
        style={"description_width": "initial"},
    )
    paper_style = W.Checkbox(value=False, description="Art-style concepts")
    paper_note = W.HTML(
        "<div style='background:#eef3ff;border-left:4px solid #4d6bfe;"
        "padding:8px 10px;border-radius:6px;color:#17305e;margin:6px 0;font-size:12px'>"
        "<b>Paper dataset mode:</b> Bulk ZIP runs Nightshade Algorithm 1 — "
        "CLIP-ranked prompts, N_p anchors, one anchor per image, 512×512 square "
        "crops, Adam 500, squared latent L2, LPIPS p=0.07. "
        "Single image runs the same per-image objective with N_p=1."
        "</div>",
        layout=W.Layout(display="none"),
    )
    preset = W.Dropdown(options=["LOW", "DEFAULT", "HIGH"], value="DEFAULT", description="Intensity")
    rq = W.IntSlider(value=1, min=0, max=3, step=1, description="Render quality")
    optimizer = W.Dropdown(options=["pgd", "adam"], value="pgd", description="Optimizer")
    target_mode = W.Dropdown(options=["img2img", "txt2img"], value="img2img", description="Target image")
    steps = W.IntSlider(value=150, min=10, max=700, step=10, description="Steps")
    budget = W.FloatSlider(value=0.022, min=0.01, max=0.20, step=0.001, description="LPIPS budget", readout_format=".3f")
    lr = W.FloatSlider(value=0.01, min=0.0001, max=0.2, step=0.001, description="Learning rate", readout_format=".3f")
    mask = W.Checkbox(value=False, description="Target mask")
    see_think = W.Checkbox(value=False, description="See it think (single image)")
    vary_target = W.Checkbox(value=True, description="Vary target each run")
    debug = W.Checkbox(value=False, description="Debug logs")
    fast = W.Checkbox(value=False, description="Fast mode (approx.)")
    slicing = W.Checkbox(value=True, description="Memory slicing")
    slicing_help = W.HTML(
        "<small>Memory slicing splits attention/VAE work into chunks: "
        "lower VRAM, slightly slower. It does not change the math or the "
        "objective, only floating-point order. Glaze app mode uses only the "
        "VAE, so it needs much less VRAM than the Nightshade pipeline.</small>"
    )
    run = W.Button(description="Protect my art", button_style="success", icon="paint-brush")
    download = W.Button(description="Download result", disabled=True, icon="download")
    status = W.HTML("Ready.")
    elapsed = W.HTML("Elapsed: 0.0 s")
    total = W.HTML("")
    out = W.Output()
    before = W.Image(width=320)
    after = W.Image(width=320)
    preview = W.HBox([W.VBox([W.HTML("<b>Original</b>"), before]), W.VBox([W.HTML("<b>Protected</b>"), after])])
    think_status = W.HTML("")
    think_row = W.HBox(
        [],
        layout=W.Layout(width="100%", overflow="auto", flex_flow="row nowrap"),
    )
    think_row.add_class("shade-think-row")
    think_cards = []
    think_page_end = 0
    think_earlier = W.Button(description="◀ Earlier", layout=W.Layout(width="110px"))
    think_latest = W.Button(description="Latest ▶", layout=W.Layout(width="100px"))
    think_page_label = W.HTML("")
    think_nav = W.HBox([think_earlier, think_latest, think_page_label])
    noise_title = W.HTML("")
    noise_image = W.Image(width=240)
    noise_info = W.HTML("")
    noise_box = W.VBox(
        [noise_title, noise_image, noise_info],
        layout=W.Layout(display="none", width="100%"),
    )


    zip_upload = W.FileUpload(accept=".zip", multiple=False, description="Upload ZIP")
    bulk_run = W.Button(description="Protect ZIP", button_style="success", icon="file-archive")
    bulk_download = W.Button(description="Download ZIP", disabled=True, icon="download")
    bulk_progress = W.IntProgress(value=0, min=0, max=1, description="Images")
    bulk_count = W.HTML("0 / 0 images")
    bulk_timer = W.HTML("Elapsed: 0.0 s")
    bulk_status = W.HTML("Upload a ZIP of images you own.")
    bulk_out = W.Output()
    bulk_last = {"path": None}

    def apply_app_defaults(*_):
        family, variant = method.value.split("-", 1)
        if variant != "app":
            return
        if family == "glaze":
            cfg = glaze_app_config(preset.value, rq.value)
        else:
            cfg = app_config(preset.value, rq.value)
        steps.value = cfg.steps
        budget.value = cfg.lpips_budget
        lr.value = cfg.lr
        optimizer.value = "pgd"
        target_mode.value = "img2img"
        mask.value = False if family == "glaze" else True

    def on_method(change=None):
        family, variant = method.value.split("-", 1)
        preset.disabled = variant != "app"
        rq.disabled = variant != "app"
        auto.disabled = family == "glaze" and variant == "app"
        target.disabled = family == "glaze" and variant == "app"
        target.description = "Target style" if family == "glaze" and variant == "research" else "Target concept"
        is_app = variant == "app"
        app_warning.layout.display = "" if is_app else "none"
        if family == "glaze" and variant == "app":
            label_note.value = "<small>Glaze 2.2 app is <b>untargeted</b>; the target/concept fields are ignored.</small>"
        elif family == "glaze" and variant == "research":
            label_note.value = "<small><b>Target style</b> is a style prompt, e.g. <i>an oil painting by Van Gogh</i>. Auto style selection needs CLIP.</small>"
        else:
            label_note.value = "<small><b>Concept</b> is what the image is; <b>Target</b> is what the poison points to. ALT uses the source tag, falling back to the target.</small>"
        target_mode.disabled = variant != "app" or family == "glaze"
        mask.disabled = variant != "app" or family == "glaze"
        optimizer.disabled = variant != "app"
        if family == "glaze" and variant == "app":
            apply_app_defaults()
            optimizer.disabled = True
            target_mode.value = "img2img"
            mask.value = False
        elif family == "glaze" and variant == "research":
            cfg = glaze_research_config()
            steps.value = cfg.steps
            budget.value = cfg.lpips_budget
            lr.value = cfg.lr
            optimizer.value = "adam"
            target_mode.value = "img2img"
            mask.value = False
            if target.value.strip() in ("", "cat"):
                target.value = "an oil painting by Vincent van Gogh"
        elif variant == "paper":
            cfg = paper_config()
            steps.value = cfg.steps
            budget.value = cfg.lpips_budget
            lr.value = cfg.lr
            optimizer.value = "adam"
            target_mode.value = "txt2img"
            mask.value = False
        else:
            apply_app_defaults()
            target_mode.value = "img2img"
            mask.value = True
            optimizer.disabled = False
        update_paper_visibility()

    def update_paper_visibility(*_):
        if easy_mode.value:
            for w in (paper_n, paper_style, paper_note):
                w.layout.display = "none"
            return
        show = method.value == "nightshade-paper"
        for w in (paper_n, paper_style, paper_note):
            w.layout.display = "" if show else "none"

    def choose_easy_target():
        if not easy_mode.value:
            return
        if method.value == "nightshade-paper":
            pool = PAPER_STYLE_CONCEPTS if is_style_concept(easy_art.value) else PAPER_OBJECT_CONCEPTS
            target.value = random.choice(pool)
        elif method.value == "glaze-research":
            target.value = random.choice(glaze_research_config().glaze_style_candidates)

    def render_easy_plan(*_):
        if not easy_mode.value:
            return
        art = easy_art.value.strip() or "your artwork"
        if method.value == "nightshade-paper":
            concept = target.value or "a random concept"
            easy_plan.value = (
                "<div style='background:#fff8e6;border-left:5px solid #d99b00;"
                "padding:10px 12px;border-radius:6px;color:#4a3300;margin:8px 0'>"
                f"<b>Your artwork:</b> {art}<br>"
                f"<b>Target {'style' if is_style_concept(art) else 'concept'}:</b> “{concept}”<br>"
                "This is a deliberate mismatch: the model learns the wrong idea from "
                "your image, so later copies drift away from your style. The concept "
                "is random so there is no fixed pattern to remove."
                "</div>"
            )
        elif method.value == "glaze-research":
            style = target.value or "a random style"
            easy_plan.value = (
                "<div style='background:#eef7ee;border-left:5px solid #2e8b57;"
                "padding:10px 12px;border-radius:6px;color:#163b24;margin:8px 0'>"
                f"<b>Your artwork:</b> {art}<br>"
                f"<b>Target style:</b> “{style}”<br>"
                "Think of it as teaching the model the wrong art style. If someone "
                "trains on your image, the imitation should drift toward this target "
                "instead of matching your real work. The style is random each run."
                "</div>"
            )

    def apply_easy_visibility(*_):
        easy = easy_mode.value
        advanced = [
            method, method_note, app_warning, target, source, auto, label_note, easy_art,
            paper_n, paper_style, paper_note,
            preset, rq, optimizer, target_mode, steps, budget, lr, mask,
            see_think, vary_target, fast, slicing, slicing_help, debug,
            think_status, think_row, think_nav, noise_box,
        ]
        for widget in advanced:
            widget.layout.display = "none" if easy else ""
        for widget in (easy_help, easy_art, goal, easy_strength, easy_plan):
            widget.layout.display = "" if easy else "none"
        if easy:
            method.value = goal.value
            if method.value == "nightshade-paper":
                auto.value = True
            app_warning.layout.display = "none"
            choose_easy_target()
            render_easy_plan()
        else:
            on_see_think()
        update_paper_visibility()

    def on_goal(change=None):
        if easy_mode.value:
            method.value = goal.value
            if goal.value == "nightshade-paper":
                auto.value = True
            choose_easy_target()
            render_easy_plan()

    def on_see_think(change=None):
        if see_think.value:
            think_status.layout.display = ""
            think_row.layout.display = ""
            think_nav.layout.display = ""
        else:
            think_status.layout.display = "none"
            think_row.layout.display = "none"
            think_nav.layout.display = "none"
            noise_box.layout.display = "none"

    preset.observe(apply_app_defaults, names="value")
    rq.observe(apply_app_defaults, names="value")
    method.observe(on_method, names="value")
    easy_mode.observe(apply_easy_visibility, names="value")
    goal.observe(on_goal, names="value")
    easy_art.observe(render_easy_plan, names="value")
    see_think.observe(on_see_think, names="value")

    def pil_png_bytes(image):
        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        return buf.getvalue()

    def png_bytes(path):
        return pil_png_bytes(Image.open(path))

    def make_card(title, image):
        return W.VBox(
            [
                W.Image(value=pil_png_bytes(image), width=160),
                W.HTML(f"<div style='font-size:11px;color:#ffffff;width:160px;line-height:1.2'>{title}</div>"),
            ],
            layout=W.Layout(width="180px", flex="0 0 auto"),
        )

    def render_think_window():
        total = len(think_cards)
        per_page = 4
        end = min(total, max(think_page_end, per_page if total else 0))
        start = max(0, end - per_page)
        children = []
        for title, image in think_cards[start:end]:
            if children:
                children.append(
                    W.HTML(
                        "<div style='font-size:30px;color:#8b98aa;padding:0 1px;"
                        "align-self:center;line-height:1'>›</div>",
                        layout=W.Layout(width="22px", flex="0 0 auto"),
                    )
                )
            children.append(make_card(title, image))
        think_row.children = tuple(children)
        if total:
            think_page_label.value = (
                f"<span style='color:#fff;font-size:11px'>showing {start + 1}–{end} of {total}</span>"
            )
        else:
            think_page_label.value = ""
        think_earlier.disabled = start <= 0
        think_latest.disabled = end >= total

    def go_earlier(_):
        nonlocal think_page_end
        think_page_end = max(4, think_page_end - 4)
        render_think_window()

    def go_latest(_):
        nonlocal think_page_end
        think_page_end = len(think_cards)
        render_think_window()

    def add_card(title, image):
        nonlocal think_page_end
        think_cards.append((title, image))
        think_page_end = len(think_cards)
        render_think_window()

    def show_think(visuals):
        nonlocal think_page_end
        think_status.value = ""
        think_cards.clear()
        think_page_end = 0
        for title, image in visuals.items():
            add_card(title, image)

    def render_event(event):
        text = event.get("text")
        title = event.get("title")
        if text:
            think_status.value = (
                "<div style='margin:8px 0;padding:8px 10px;background:#eef3ff;"
                "border-left:4px solid #4d6bfe;color:#222'><b>" + text + "</b></div>"
            )
        if title and event.get("image") is not None:
            add_card(title, event["image"])
        if event.get("noise_image") is not None:
            stats = event.get("noise_stats") or {}
            noise_box.layout.display = ""
            noise_title.value = (
                "<div style='margin:10px 0 4px;color:#fff'><b>The noise being added "
                "(exaggerated 8× so you can see it)</b></div>"
            )
            noise_image.value = pil_png_bytes(event["noise_image"])
            noise_info.value = (
                "<div style='font-size:12px;color:#fff;line-height:1.35'>"
                "Gray means no change. Colour means signal being added or removed. "
                f"Largest change: {stats.get('max', 0) * 127.5:.1f}/255 · "
                f"average: {stats.get('rms', 0) * 127.5:.2f}/255 · "
                f"touched: {stats.get('fraction', 0) * 100:.0f}% of pixels."
                "</div>"
            )

    def drain_events():
        while True:
            try:
                event = events.get_nowait()
            except queue.Empty:
                return
            render_event(event)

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
        from .models import load_analyzers, load_glaze_app_models, load_models

        family, variant = method.value.split("-", 1)
        glaze_app = family == "glaze" and variant == "app"
        kind = method.value
        if state["vae"] is None or state["kind"] != kind:
            if glaze_app:
                status.value = "Loading SD-2.1 VAE + LPIPS (first run only)…"
                time.sleep(0.05)
                _, vae, lpips, scheduler = load_glaze_app_models(
                    device=device,
                    dtype=dtype,
                    asset_dir=asset_dir,
                    lpips_checkpoint=lpips_checkpoint,
                )
                state.update(pipe=None, vae=vae, lpips=lpips, scheduler=scheduler, analyzers=None)
            else:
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
                state.update(pipe=pipe, vae=vae, lpips=lpips, scheduler=getattr(pipe, "scheduler", None))
            state["kind"] = kind
        if use_analyzers and state["analyzers"] is None:
            status.value = "Loading BLIP + CLIP (first run only)…"
            time.sleep(0.05)
            state["analyzers"] = load_analyzers(device=device, asset_dir=asset_dir)

    def build_config():
        family, variant = method.value.split("-", 1)
        if family == "glaze":
            cfg = glaze_app_config(preset.value, rq.value) if variant == "app" else glaze_research_config()
        elif variant == "paper":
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
        if variant == "paper":
            cfg = replace(cfg, paper_n=paper_n.value)
        if fast.value:
            cfg = replace(
                cfg,
                steps=min(cfg.steps, 150),
                lpips_every=2,
                resize_roundtrip=False,
            )
        if easy_mode.value and not cfg.paper:
            easy_steps = {"quick": 50, "balanced": 150, "strong": 500}[easy_strength.value]
            cfg = replace(cfg, steps=easy_steps)
        if vary_target.value:
            cfg = replace(cfg, seed=random.randrange(0, 2**31 - 1))
        return cfg

    def on_run(_):
        from .pipeline import ShadePipeline

        run.disabled = True
        download.disabled = True
        total.value = ""
        with out:
            out.clear_output()
        think_status.value = ""
        think_cards.clear()
        think_page_end = 0
        think_row.children = ()
        noise_box.layout.display = "none"
        noise_title.value = ""
        noise_info.value = ""
        while not events.empty():
            try:
                events.get_nowait()
            except queue.Empty:
                break
        try:
            path = current_upload()
            if path is None:
                raise ValueError("upload an image first")
            glaze_app = method.value == "glaze-app"
            easy = easy_mode.value
            use_auto = (not glaze_app) and bool(auto.value)
            if easy:
                choose_easy_target()
                render_easy_plan()
            is_paper = method.value == "nightshade-paper"
            concept_text = (easy_art.value.strip() if easy else source.value.strip())
            if not use_auto and not glaze_app and not target.value.strip() and not (is_paper and concept_text):
                raise ValueError("upload an image and choose a protection goal first")
            ensure_models(use_auto)
            cfg = build_config()
            out_path = Path("outputs") / f"{path.stem}-{method.value}-{int(time.time())}.png"
            out_path.parent.mkdir(exist_ok=True)
            holder = {}

            def work():
                try:
                    app = ShadePipeline(
                        state["pipe"], state["vae"], state["lpips"], cfg,
                        analyzers=state["analyzers"], scheduler=state["scheduler"],
                    )
                    def emit(event):
                        holder["events"] = holder.get("events", 0) + 1
                        events.put(event)

                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        res = app.shade_file(
                            str(path), str(out_path),
                            target=None if (use_auto or glaze_app) else target.value.strip(),
                            source_concept=(easy_art.value.strip() if easy else source.value.strip()) or None,
                            style=bool(paper_style.value),
                            auto=use_auto,
                            visualize=bool(see_think.value),
                            progress=emit if see_think.value else None,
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
                drain_events()
                elapsed.value = f"Elapsed: <b>{time.time() - t0:.1f} s</b>"
                time.sleep(0.4)
            th.join()
            drain_events()
            took = time.time() - t0
            elapsed.value = f"Elapsed: <b>{took:.1f} s</b>"
            total.value = f"Total shading time: <b>{took:.1f} s</b>"

            if "error" in holder:
                status.value = "<span style='color:#c00'><b>Error</b></span>"
                with out:
                    print(holder["error"])
                return

            res = holder["result"]
            if see_think.value and not holder.get("events"):
                show_think(res.visuals)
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
        from .paper_batch import shade_paper_zip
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
            glaze_app = method.value == "glaze-app"
            easy = easy_mode.value
            use_auto = (not glaze_app) and bool(auto.value)
            if easy:
                choose_easy_target()
                render_easy_plan()
            is_paper = method.value == "nightshade-paper"
            concept_text = (easy_art.value.strip() if easy else source.value.strip())
            if is_paper and not concept_text and not use_auto:
                raise ValueError("paper dataset mode needs a source concept (or Auto)")
            if not use_auto and not glaze_app and not target.value.strip() and not is_paper:
                raise ValueError("upload an image and choose a protection goal first")
            ensure_models(use_auto or is_paper)
            cfg = build_config()
            out_path = Path("outputs") / f"batch-{method.value}-{int(time.time())}.zip"
            out_path.parent.mkdir(exist_ok=True)
            holder = {}
            progress_state = {"idx": 0, "total": 0, "name": ""}

            def cb(idx, total, name, elapsed_s):
                progress_state.update(idx=idx, total=total, name=name)

            def work():
                try:
                    app = ShadePipeline(
                        state["pipe"], state["vae"], state["lpips"], cfg,
                        analyzers=state["analyzers"], scheduler=state["scheduler"],
                    )
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        if is_paper:
                            res = shade_paper_zip(
                                app, str(zip_path), str(out_path),
                                source_concept=concept_text or None,
                                target=None if use_auto else (target.value.strip() or None),
                                style=bool(paper_style.value),
                                num=paper_n.value,
                                auto=use_auto,
                                progress=cb,
                            )
                        else:
                            res = shade_zip(
                                app, str(zip_path), str(out_path),
                                target=None if (use_auto or glaze_app) else target.value.strip(),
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
    think_earlier.on_click(go_earlier)
    think_latest.on_click(go_latest)

    settings = W.VBox(
        [easy_mode, easy_help, easy_art, goal, easy_strength, easy_plan, speed_note, target, source, auto, label_note, method, method_note, app_warning, paper_note, paper_n, paper_style, preset, rq, optimizer, target_mode, steps, budget, lr, mask, see_think, vary_target, fast, slicing, slicing_help, debug],
        layout=W.Layout(width="390px", flex="0 0 auto"),
    )
    right = W.VBox([status, elapsed, total, preview, think_status, think_row, think_nav, noise_box, out])
    single_actions = W.VBox([upload, run, download])
    single_tab = W.HBox([single_actions, right])
    bulk_actions = W.VBox([zip_upload, bulk_run, bulk_progress, bulk_count, bulk_timer, bulk_status, bulk_download])
    bulk_tab = W.HBox([bulk_actions, bulk_out])
    tabs = W.Tab(children=[single_tab, bulk_tab])
    tabs.set_title(0, "Single image")
    tabs.set_title(1, "Bulk ZIP / Paper dataset")
    display(title, log_box, W.HBox([settings, tabs]))
    on_method()
    apply_easy_visibility()
    on_see_think()
