"""Execute only a reviewed sequence to capture a prompt notebook baseline."""

import ast
import json
import os
import sys
import time
from pathlib import Path


def capture(plan, output):
    import nbformat
    import numpy as np
    from PIL import Image
    from pycocotools.mask import encode

    source = Path(plan["source"])
    weights = Path(plan["weights"])
    if plan.get("sample"):
        if plan["source"].startswith("torchvision.models."):
            from .vision_reference import capture_registered

            return capture_registered(plan, output)
        from importlib import import_module

        from .convert_task import discover

        sys.path[:0] = [str(source / "src"), str(source)]
        spec = discover(str(source), weights, "detection", None, plan["threshold"])
        net = import_module(spec.module).from_checkpoint(
            str(weights), device=plan["device"]
        )
        image = Image.open(plan["sample"]).convert("RGB")
        start = time.perf_counter()
        out = net.predict(image, threshold=plan["threshold"])
        ms = (time.perf_counter() - start) * 1000
        items = [
            dict(xyxy=b.tolist(), class_id=int(c), score=float(s))
            for b, c, s in zip(out.xyxy, out.class_id, out.confidence, strict=True)
            if s >= plan["threshold"]
        ]
        if not items:
            raise ValueError("No detections. Choose a representative image")
        (output / "r1").mkdir(parents=True)
        image.save(output / "r1/input.png")
        req = dict(
            source="local",
            revision="r1",
            image_id="input.png",
            window=dict(x=0, y=0, width=image.width, height=image.height),
        )
        (output / "suite.json").write_text(
            json.dumps(
                [dict(request=req, expected=dict(detections=items), ms=ms)],
                allow_nan=False,
            )
        )
        return
    nb = nbformat.read(source, 4)
    indices = plan["reference_cells"]
    cell = plan["cell"]
    if (
        indices != sorted(set(indices))
        or not indices
        or not 0 <= indices[0] <= indices[-1] < cell
    ):
        raise ValueError("Choose ordered setup cells before the prediction")
    changes = plan["replace_literals"]
    if any(
        v not in (weights.name, plan["variant"], plan["device"])
        for v in changes.values()
    ):
        raise ValueError("Only weights, variant and device may be overridden")
    used = set()

    class Bind(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, str):
                if node.value in changes:
                    used.add(node.value)
                    node.value = changes[node.value]
                if node.value == weights.name:
                    node.value = str(weights)
            return node

    os.chdir(source.parent)
    sys.path.insert(0, str(source.parent))
    ns = {"__name__": "__main__"}
    image = None
    for n in indices:
        tree = Bind().visit(ast.parse(nb.cells[n].source))
        for stmt in tree.body:
            call = stmt.value if isinstance(stmt, ast.Expr) else None
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Attribute)
                and call.func.attr == "set_image"
            ):
                if (
                    len(call.args) != 1
                    or call.keywords
                    or not isinstance(call.args[0], ast.Name)
                ):
                    raise ValueError(
                        "Provide a frozen suite for custom image transforms"
                    )
                image = ns[call.args[0].id].copy()
                start = time.perf_counter()
            exec(
                compile(ast.Module(body=[stmt], type_ignores=[]), f"cell-{n}", "exec"),
                ns,
            )
    if (
        used != set(changes)
        or image is None
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
    ):
        raise ValueError("Check literal overrides and set_image RGB uint8")
    body = ast.parse(nb.cells[cell].source).body
    if len(body) != 1 or not isinstance(body[0], (ast.Assign, ast.Expr)):
        raise ValueError("Select one prediction expression")
    call = body[0].value
    if (
        not isinstance(call, ast.Call)
        or not isinstance(call.func, ast.Attribute)
        or call.func.attr != "predict"
        or call.args
        or any(
            k.arg not in {"box", "point_coords", "point_labels", "multimask_output"}
            for k in call.keywords
        )
    ):
        raise ValueError("Unsupported prediction expression")
    args = {
        k.arg: eval(compile(ast.Expression(k.value), "prompt", "eval"), ns)
        for k in call.keywords
    }
    if args.get("multimask_output") is not False:
        raise ValueError("Expected one mask")
    fn = eval(compile(ast.Expression(call.func), "prediction", "eval"), ns)
    masks, scores, _ = fn(**args)
    ms = (time.perf_counter() - start) * 1000
    if len(masks) != 1 or len(scores) != 1 or tuple(masks[0].shape) != image.shape[:2]:
        raise ValueError("Expected one image-sized mask and score")
    rle = encode(np.asfortranarray(masks[0], dtype=np.uint8))
    rle["counts"] = rle["counts"].decode("ascii")
    prompt = {}
    for key, field in (
        ("box", "box"),
        ("point_coords", "points"),
        ("point_labels", "labels"),
    ):
        if args.get(key) is not None:
            value = np.asarray(args[key])
            prompt[field] = (value.reshape(4) if key == "box" else value).tolist()
    h, w = image.shape[:2]
    (output / "r1").mkdir(parents=True)
    Image.fromarray(image).save(output / "r1/input.png")
    request = dict(
        source="local",
        revision="r1",
        image_id="input.png",
        window=dict(x=0, y=0, width=w, height=h),
        prompt=prompt,
    )
    case = dict(
        request=request,
        expected={"masks": [dict(mask=rle, score=float(scores[0]))]},
        ms=ms,
    )
    (output / "suite.json").write_text(json.dumps([case], allow_nan=False))


if __name__ == "__main__":
    capture(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
