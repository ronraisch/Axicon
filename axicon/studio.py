"""Loopback workspace for one trusted researcher. No remote repository uploads."""

import json
import subprocess
from pathlib import Path

import numpy as np

from .quality import hard_examples
from .research import convert, inventory


def local(root, value):
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError("outside workspace")
    return path


def visualize(bundle, index, zoom=1):
    from PIL import Image, ImageDraw

    index = int(index)
    with np.load(bundle, allow_pickle=False) as b:
        x = b["pixels"][index]
        base = Image.fromarray(np.moveaxis(x, 0, -1).squeeze()).convert("RGB")
        images = []
        details = {"sample": index}
        if "labels" in b:
            details["truth"] = b["labels"][index].tolist()
        for key in ["research", "service", "optimized"]:
            img = base.copy()
            if key in b:
                score = b[key][index]
                p = np.exp(score - score.max())
                details[key] = {
                    "class_id": int(score.argmax()),
                    "confidence": float(p.max() / p.sum()),
                }
            if key + "_mask" in b:
                mask = Image.fromarray(
                    (b[key + "_mask"][index] > 0).astype("uint8") * 110
                )
                img.paste((0, 210, 155), mask=mask)
            draw = ImageDraw.Draw(img)
            if key + "_shapes" in b:
                for item in json.loads(str(b[key + "_shapes"][index])):
                    if "xyxy" in item:
                        draw.rectangle(item["xyxy"], outline="#f97316", width=2)
                    if "polygon" in item:
                        draw.polygon(
                            [tuple(v) for v in item["polygon"]],
                            outline="#00ffb3",
                            width=2,
                        )
                    if "trail" in item:
                        draw.line(
                            [tuple(v) for v in item["trail"]], fill="yellow", width=2
                        )
            images.append(
                img.resize(
                    tuple(int(n * zoom) for n in img.size), Image.Resampling.NEAREST
                )
            )
        from PIL import ImageChops

        diff = ImageChops.difference(images[0], images[2])
        if "optimized" in b:
            details["max_score_delta"] = float(
                np.max(np.abs(b["optimized"][index] - b["research"][index]))
            )
        return *images, diff, details


def build(root, monitor=None):
    import gradio as gr

    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("workspace directory required")

    def scan(path):
        data = inventory(local(root, path))

        def choose(key):
            items = data[key]
            return gr.Dropdown(
                choices=items, value=items[0] if len(items) == 1 else None
            )

        return choose("models"), choose("weights"), data

    def create(
        folder, model, weights, project, h, w, mean, std, device, drop, latency, batch
    ):
        if not model or not weights:
            raise gr.Error("Select a model and state_dict")
        base = local(root, folder)
        file, cls = model.rsplit(":", 1)

        def parse(text):
            return [float(x) for x in text.split(",")] if text.strip() else None

        return convert(
            f"{local(base, file)}:{cls}",
            local(base, weights),
            local(root, project),
            [int(h), int(w)],
            parse(mean),
            parse(std),
            device,
            float(drop) / 100,
            int(latency),
            int(batch),
        )

    def run(project, tune, test, out, image, mode):
        folder = local(root, project)
        dest = local(folder, out).relative_to(folder)
        if mode == "Classifier":
            args = [
                "release",
                str(local(root, tune)),
                str(local(root, test)),
                "--image",
                image,
            ]
        else:
            args = ["optimize-video", "--search", str(local(root, tune))]
        proc = subprocess.run(
            ["axicon", *args, "--output", str(dest)],
            cwd=folder,
            text=True,
            capture_output=True,
            timeout=7200,
            check=False,
        )
        if proc.returncode:
            raise gr.Error((proc.stderr or proc.stdout)[-1500:])
        d = folder / dest
        import shutil
        import tempfile

        target = Path(tempfile.mkdtemp(prefix="axicon-report-")) / "report.html"
        shutil.copyfile(
            d / ("release.html" if mode == "Classifier" else "report.html"), target
        )
        return (
            json.loads(
                (
                    d / ("summary.json" if mode == "Classifier" else "trials.json")
                ).read_text()
            ),
            str((d / "comparison.npz").relative_to(root))
            if mode == "Classifier"
            else gr.skip(),
            str(target),
        )

    def show(path, i, zoom):
        *images, details = visualize(local(root, path), i, zoom)
        cards = []
        for name in ["research", "service", "optimized"]:
            if name in details:
                item = details[name]
                cards.append(
                    f"**{name.capitalize()}** &nbsp; {item['class_id']} · {item['confidence']:.2%}"
                )
        return (
            *images,
            details,
            " &nbsp; | &nbsp; ".join([f"**Label** {details.get('truth', '—')}", *cards])
            if cards
            else "Shared frame",
        )

    def open_bundle(path):
        with np.load(local(root, path), allow_pickle=False) as b:
            n = len(b["pixels"])
            hard = (
                hard_examples(b, n)
                if all(k in b for k in ("labels", "research", "optimized"))
                else list(range(n))
            )
            return gr.Slider(
                minimum=0, maximum=max(1, n - 1), step=1, value=0, interactive=n > 1
            ), hard

    def refresh():
        if not monitor:
            return {"hint": "Start Studio with --monitor http://127.0.0.1:8090"}
        import httpx

        return httpx.get(
            monitor.rstrip("/") + "/status", timeout=3, trust_env=False
        ).json()

    with gr.Blocks(title="Axicon Studio", analytics_enabled=False) as ui:
        gr.Markdown(
            "# Axicon Studio\nResearch replay   /   Model comparison   /   Release review"
        )
        gr.Markdown(
            "Run only reviewed projects. Paths are relative to the selected workspace. Data stays local unless you enable an external integration."
        )
        with gr.Tab("Ship", id="ship"):
            import html

            from .ship import Shipper, prepare

            launcher = Shipper(root)

            def card(title, subtitle, links=""):
                return f"""<div style="background:#10131b;border-radius:20px;padding:26px 30px;color:white;font-family:system-ui;min-height:165px">
                <div style="letter-spacing:3px;color:#ccff34;font-size:14px;font-weight:800">/// AXICON &nbsp; / &nbsp; STUDIO</div>
                <div style="color:#f9fafb!important;font-family:Arial,sans-serif;font-size:33px;overflow-wrap:anywhere;letter-spacing:-1.4px;font-weight:750;line-height:1.25;margin:13px 0">{html.escape(title)}</div>
                <div style="color:#d6d9e1;font-family:Arial,sans-serif;font-size:17px">{html.escape(subtitle)}</div>{links}</div>"""

            def describe(path):
                try:
                    recipe = prepare(root, path)
                    registered = recipe.source.startswith("torchvision.models.")
                    return card(
                        recipe.source.split(":")[-1]
                        if registered
                        else Path(recipe.source).name,
                        (
                            "LIBRARY BASELINE · "
                            if registered and not recipe.reference_root
                            else ""
                        )
                        + f"{recipe.task.upper()}   /   {recipe.variant or 'model'}   /   {recipe.device.upper()}   /   "
                        + (
                            f"cell {recipe.cell}"
                            if recipe.cell is not None
                            else (
                                Path(recipe.sample).name
                                if recipe.sample
                                else "frozen suite"
                            )
                        ),
                    )
                except Exception as e:
                    return card("From notebook to service.", str(e))

            profiles = sorted(
                str(f.relative_to(root))
                for f in root.glob("*/ship.yaml")
                if not f.is_symlink()
            )
            if (root / "ship.yaml").is_file():
                profiles.insert(0, "ship.yaml")
            first = profiles[0] if len(profiles) == 1 else None
            from . import autoship

            with gr.Row():
                folder = gr.Textbox(label="Research folder", value=".")
                device = gr.Radio(["cpu", "cuda"], value="cpu", label="Preview device")
                scan_project = gr.Button("Scan folder")
            with gr.Row():
                selected = gr.Dropdown(
                    label="Model and reference", choices=[], interactive=True
                )
                generate = gr.Button("Create profile")

            with gr.Accordion(
                "Custom code or uncertain results? Prepare agent handoff", open=False
            ):
                inspect_code = gr.Button("Collect entrypoints")
                handoff = gr.Textbox(
                    label="Copy to your coding agent · local paths only",
                    lines=8,
                    interactive=False,
                )

                def make_brief(folder):
                    from .registry import brief

                    return brief(local(root, folder))

                inspect_code.click(make_brief, folder, handoff)

            def inspect_folder(folder, device):
                try:
                    items = list(autoship.options(root, folder, device))
                    return gr.Dropdown(
                        choices=items, value=items[0] if len(items) == 1 else None
                    )
                except Exception as e:
                    raise gr.Error(str(e)) from e

            def write_profile(folder, device, item):
                try:
                    path = autoship.create(root, folder, device, item)
                    return gr.Dropdown(choices=[*profiles, path], value=path)
                except Exception as e:
                    raise gr.Error(str(e)) from e

            with gr.Row():
                with gr.Column(scale=3, elem_id="ship-left"):
                    summary = gr.HTML(
                        describe(first)
                        if first
                        else card(
                            "From notebook to service.",
                            "Select a reviewed ship.yaml in this workspace.",
                        )
                    )
                    choice = gr.Dropdown(
                        choices=profiles,
                        value=first,
                        allow_custom_value=True,
                        label="Reviewed release profile",
                        elem_id="ship-profile",
                    )
                    scan_project.click(
                        lambda: (None, None), None, [choice, selected]
                    ).then(inspect_folder, [folder, device], selected)
                    generate.click(write_profile, [folder, device, selected], choice)
                    choice.change(describe, choice, summary)
                    launch = gr.Button(
                        "Ship this model", variant="primary", elem_id="ship-model"
                    )
                    gr.Markdown(
                        "Runs reviewed Python cells and package builds locally. No remote push or cluster rollout."
                    )
                with gr.Column(scale=2):
                    stages = [
                        "Research baseline",
                        "Convert inference",
                        "Package service",
                        "Start FastAPI",
                        "Verify research parity",
                        "Generate Git repo and CI",
                    ]

                    def timeline(stage, video=False, repo=True):
                        active = [
                            v
                            for v in stages
                            if not (
                                v == stages[3] and video or v == stages[5] and not repo
                            )
                        ]
                        i = (
                            active.index(stage)
                            if stage in active
                            else len(active)
                            if stage == "Ready"
                            else -1
                        )
                        return (
                            '<div style="border:1px solid #9197aa65;border-radius:18px;padding:16px 24px">'
                            + "".join(
                                f'<div style="padding:11px 0;font-size:17px"><b style="color:#099676">{"✓" if j < i else "▶" if j == i else "○"}</b> &nbsp; {v}</div>'
                                for j, v in enumerate(active)
                            )
                            + "</div>"
                        )

                    steps = gr.HTML(timeline(""))
                    stop = gr.Button("Stop preview")
            with gr.Accordion("Review the run plan", open=False):

                def review(path):
                    if not path:
                        return "Select a profile or enter its workspace-relative path."
                    try:
                        p = prepare(root, path)
                        parts = [local(root, path).read_text()]
                        if p.reference_cells:
                            import nbformat

                            nb = nbformat.read(p.source, 4)
                            for n in [*p.reference_cells, p.cell]:
                                parts.append(f"# Cell {n}\n" + nb.cells[n].source)
                        return "\n\n".join(parts)
                    except Exception as exc:
                        return str(exc)

                plan = gr.Code(
                    value=review(first),
                    interactive=False,
                    label="Profile and selected research cells",
                )
                choice.change(review, choice, plan)
            result = gr.JSON(label="Run evidence", visible=False)

            def run_ship(path):
                if not path:
                    raise gr.Error("Choose a reviewed profile")
                try:
                    recipe = prepare(root, path)
                    for event in launcher.ship(path):
                        stage = event["stage"]
                        status = card(stage, event["run"])
                        if stage == "Ready":
                            report = event["report"]
                            url = event["url"]
                            links = ""
                            if url:
                                links = " ".join(
                                    f'<a style="color:#ccff34;font-weight:bold;margin-right:18px" href="{url}{route}" target="_blank">{name} ↗</a>'
                                    for route, name in [
                                        ("/dashboard", "Dashboard"),
                                        ("/docs", "API"),
                                        ("/metrics", "Metrics"),
                                    ]
                                )
                            if recipe.reference_cells:
                                from .ship import overlay

                                thumb = overlay(root / event["run"])
                                links += f'<img style="display:block;margin-top:15px;border-radius:10px;max-width:100%;max-height:250px" src="data:image/jpeg;base64,{thumb}" alt="Verified mask over the research image">'
                            status = card(
                                (
                                    "Library replay passed"
                                    if recipe.source.startswith("torchvision.models.")
                                    and not recipe.reference_root
                                    else ("Service live" if url else "Replay passed")
                                ),
                                f"{report['matched']}/{report['samples']} matched  ·  P95 {report['service_p95_ms']:.1f} ms  ·  Local",
                                links,
                            )
                        yield (
                            status,
                            timeline(
                                stage, recipe.task == "tracking", bool(recipe.catalog)
                            ),
                            gr.JSON(value=event, visible=True),
                        )
                except Exception as e:
                    yield (
                        card("Release blocked", str(e)),
                        timeline(""),
                        gr.JSON(value={"error": str(e)}, visible=True),
                    )

            launch.click(
                run_ship,
                choice,
                [summary, steps, result],
                api_name="ship_model",
                show_progress="hidden",
                concurrency_id="shipping",
            )
            stop.click(
                lambda: (card("Preview stopped", launcher.stop()), timeline("")),
                None,
                [summary, steps],
                concurrency_id="shipping",
            )
        with gr.Tab("01   Import"):
            with gr.Row():
                folder = gr.Textbox(label="Research folder", value=".")
                scan_button = gr.Button("Scan repository", variant="primary")
            with gr.Row():
                model = gr.Dropdown(label="Torch model", choices=[])
                weights = gr.Dropdown(label="State dictionary", choices=[])
                project = gr.Textbox(label="Service folder", value="service")
            with gr.Row():
                h = gr.Number(value=28, label="Height", precision=0)
                w = gr.Number(value=28, label="Width", precision=0)
                mean = gr.Textbox(label="Mean · auto if blank")
                std = gr.Textbox(label="Std · auto if blank")
            with gr.Row():
                device = gr.Radio(["cpu", "cuda"], value="cpu", label="Target")
                batch = gr.Number(value=8, label="Max batch", precision=0)
                drop = gr.Number(value=0, label="Allowed loss · percentage points")
                latency = gr.Number(value=200, label="P95 budget · ms")
            make = gr.Button("Extract classifier", variant="primary")
            info = gr.JSON(label="Inventory and migration")
            scan_button.click(scan, folder, [model, weights, info], api_name="scan")
            make.click(
                create,
                [
                    folder,
                    model,
                    weights,
                    project,
                    h,
                    w,
                    mean,
                    std,
                    device,
                    drop,
                    latency,
                    batch,
                ],
                info,
                api_name="extract",
            )
        with gr.Tab("02   Evaluate"):
            gr.Markdown(
                "Uses the service folder from Import. Classifier holdout must include original normalized pixels and scores. For an existing video service select its search YAML."
            )
            mode = gr.Radio(
                ["Classifier", "Video"], value="Classifier", label="Workflow"
            )
            with gr.Row():
                tune = gr.Textbox(label="Tuning NPZ or search YAML", value="tune.npz")
                test = gr.Textbox(label="Independent holdout NPZ", value="holdout.npz")
            with gr.Row():
                out = gr.Textbox(
                    label="New output folder inside service", value="release"
                )
                image = gr.Textbox(
                    label="Target image", value="example.invalid/axicon:review"
                )
            launch = gr.Button("Run evaluation", variant="primary")
            report = gr.File(label="Offline report")
            results = gr.JSON(label="Evaluation")
        with gr.Tab("03   Compare"):
            path = gr.Textbox(
                label="Comparison bundle", value="service/release/comparison.npz"
            )
            with gr.Row():
                load = gr.Button("Load samples", variant="primary")
                jump = gr.Button("Next hard example")
                zoom = gr.Slider(1, 8, step=1, value=5, label="Shared zoom")
            slider = gr.Slider(0, 1, step=1, value=0, label="Frame or sample")
            hard = gr.State([])
            with gr.Row():
                outs = [
                    gr.Image(label=k, interactive=False, format="png", height=275)
                    for k in ["Research", "Service", "Optimized"]
                ]
            badges = gr.Markdown()
            details = gr.JSON(label="Predictions")
            diff = gr.Image(
                label="Overlay difference · research vs optimized",
                height=160,
                format="png",
            )
            render = [*outs, diff, details, badges]
            load.click(open_bundle, path, [slider, hard]).then(
                show, [path, slider, zoom], render
            )
            jump.click(
                lambda h, i: (
                    h[(h.index(i) + 1) % len(h)] if i in h else h[0] if h else 0
                ),
                [hard, slider],
                slider,
            ).then(show, [path, slider, zoom], render)
            for ctrl in (zoom, slider):
                ctrl.release(show, [path, slider, zoom], render)
            launch.click(
                run,
                [project, tune, test, out, image, mode],
                [results, path, report],
                api_name="evaluate",
            )
        with gr.Tab("04   Plan"):
            from .desk import plan as estimate

            gr.Markdown(
                "### Capacity from measured trials\nThe estimate reserves 20% headroom per replica. Confirm the result under sustained load."
            )
            with gr.Row():
                trial_path = gr.Textbox(
                    label="Trials JSON", value="service/release/trials.json"
                )
                target = gr.Number(
                    label="Required frames or tiles per second", value=1000
                )
                budget = gr.Number(label="Latency ceiling · ms", value=200)
            floor = gr.Slider(
                0,
                1,
                value=0,
                step=0.01,
                label="Minimum quality across metrics · 0 allows unscored trials",
            )
            plan = gr.Button("Estimate replicas", variant="primary")
            chart = gr.ScatterPlot(
                x="rate",
                y="quality",
                title="Passing trials · measured rate vs minimum quality",
                tooltip=["trial", "replicas", "rate", "quality"],
            )

            def explore(file, fps, ms, minimum):
                import pandas as pd

                rows = estimate(
                    json.loads(local(root, file).read_text()), fps, ms, minimum
                )
                return rows, pd.DataFrame(
                    [
                        (
                            r.get("trial", i),
                            r["replicas"],
                            r["tiles_s"],
                            r["quality_floor"],
                        )
                        for i, r in enumerate(rows)
                        if r["quality_floor"] is not None
                    ],
                    columns=["trial", "replicas", "rate", "quality"],
                )

            table = gr.JSON(label="Passing configurations")
            plan.click(explore, [trial_path, target, budget, floor], [table, chart])
        with gr.Tab("05   Live"):
            live = gr.JSON(label="Live status · rolling sample")
            gr.Button("Refresh").click(refresh, None, live)
            gr.Timer(3, active=bool(monitor)).tick(refresh, None, live)
        with gr.Tab("06   Vision tasks"):
            gr.Markdown(
                "### Convert a reviewed repository or installed builder\nInstall the research package in the Studio environment first. A package build executes project code. Use the shared dimensions, target device and service folder from Import."
            )
            task = gr.Radio(
                ["detection", "segmentation", "dense", "tracking"],
                value="detection",
                label="Task",
            )
            source = gr.Textbox(
                label="Reviewed repository, notebook or torchvision module:factory"
            )
            cell = gr.Textbox(label="Notebook cell index · optional, starts at zero")
            file = gr.Textbox(label="Checkpoint path under workspace")
            variant = gr.Textbox(label="Registry variant if ambiguous")
            threshold = gr.Slider(0, 1, value=0.5, label="Detection threshold")
            service = gr.Textbox(label="Unique service name", value="vision")
            go = gr.Button("Convert inference package", variant="primary")
            converted = gr.JSON(label="Frozen inference contract")

            def invoke(cwd, args):
                result = subprocess.run(
                    ["axicon", *args],
                    cwd=cwd,
                    capture_output=True,
                    text=True,
                    timeout=7200,
                )
                if result.returncode:
                    raise gr.Error(result.stderr[-1000:])
                return json.loads(result.stdout)

            def adapt(
                task,
                source,
                file,
                variant,
                threshold,
                service,
                h,
                w,
                device,
                project,
                cell,
            ):
                package = source if ":" in source else str(local(root, source))
                args = [
                    "convert",
                    package,
                    str(local(root, file)),
                    str(local(root, project)),
                    "--task",
                    task,
                    "--size",
                    str(int(h)),
                    str(int(w)),
                    "--threshold",
                    str(threshold),
                    "--name",
                    service,
                    "--device",
                    device,
                    "--batch",
                    "1",
                ]
                if cell.strip():
                    args.extend(["--cell", str(int(cell))])
                if variant:
                    args.extend(["--variant", variant])
                return invoke(root, args)

            go.click(
                adapt,
                [
                    task,
                    source,
                    file,
                    variant,
                    threshold,
                    service,
                    h,
                    w,
                    device,
                    project,
                    cell,
                ],
                converted,
                api_name="convert_task",
            )
            suite = gr.Textbox(label="Frozen upstream suite directory")
            stage = gr.Radio(
                ["integration", "production"],
                value="integration",
                label="Local comparison label",
            )
            go_test = gr.Button("Replay and compare")
            check = gr.JSON()
            go_test.click(
                lambda project, suite, stage: invoke(
                    local(root, project),
                    ["certify", str(local(root, suite)), "--stage", stage],
                ),
                [project, suite, stage],
                check,
            )
        with gr.Tab("07   הפעלה"):
            from . import Config
            from .organization import QUESTIONS, contract, read, resolve

            gr.Markdown(
                "### בחירת שירותים מהקטלוג הארגוני\nהבחירה חלה על תיקיית השירות ממסך Import. אין להזין סיסמאות או מפתחות. שירות חדש נרשם פעם אחת בקטלוג באמצעות הפניה ל־Secret."
            )
            catalog_path = gr.Textbox(label="קטלוג ארגוני", value="catalog.yaml")
            refresh_catalog = gr.Button("טעינת קטלוג")
            selectors = [
                gr.Dropdown(label=k, choices=[])
                for k in [
                    "צוות אחראי",
                    "סביבות OpenShift",
                    "מקור פיקסלים",
                    "RabbitMQ",
                    "תקציב כולל",
                    "יעד קצב והשהיה",
                    "סף איכות",
                ]
            ]

            def options(path):
                cat = read(local(root, path))
                return [
                    gr.Dropdown(
                        choices=[(x["label"], k) for k, x in cat[g].items()], value=None
                    )
                    for g in QUESTIONS.values()
                ]

            refresh_catalog.click(options, catalog_path, selectors, api_name="catalog")
            layout = gr.Radio(
                ["standalone", "submodule"], label="מבנה הרפו", value="standalone"
            )
            dash = gr.Radio(
                ["enabled", "internal"],
                label="אתר OpenShift או גישה פנימית",
                value="enabled",
            )
            dest = gr.Textbox(label="תיקייה חדשה לרכיב המבצעי", value="operational")
            remote = gr.Textbox(label="כתובת Git ללא פרטי התחברות, חובה עבור submodule")
            preview = gr.Button("הצגת חוזי אינטגרציה")
            commit = gr.Button("יצירת רפו מקומי וקובצי CI", variant="primary")
            result = gr.JSON(label="תוצאה")
            fields = [project, catalog_path, layout, dash, dest, remote, *selectors]

            def onboard(save, project, path, layout, dash, dest, remote, *values):
                import tempfile

                folder = local(root, project)
                catalog = local(root, path)
                answers = dict(
                    zip(QUESTIONS, values, strict=True), layout=layout, dashboard=dash
                )
                if not save:
                    plans = resolve(
                        Config.model_validate(read(folder / "axicon.yaml")),
                        read(catalog),
                        answers,
                    )
                    return {k: contract(v) for k, v in plans.items()}
                with tempfile.TemporaryDirectory() as td:
                    f = Path(td) / "answers.json"
                    f.write_text(json.dumps(answers))
                    return invoke(
                        folder,
                        [
                            "commission",
                            "--catalog",
                            str(catalog),
                            "--answers",
                            str(f),
                            "--destination",
                            str(local(root, dest)),
                        ]
                        + (["--remote", remote] if remote else []),
                    )

            preview.click(lambda *args: onboard(False, *args), fields, result)
            commit.click(lambda *args: onboard(True, *args), fields, result)
    return ui
