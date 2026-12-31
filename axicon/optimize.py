"""Select a backend against independent tuning and holdout fixtures."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import yaml

from . import Tile, load
from .engine import Engine
from .hardware import threads, gpu_info


def export(c, x, dest):
    import torch

    net = load(c.entrypoint)().load_model(c.weights).eval()
    sample = torch.from_numpy(x[:1])
    with torch.inference_mode():
        names = list(net(sample))
        torch.onnx.export(
            net,
            (sample,),
            str(dest),
            input_names=["pixels"],
            output_names=names,
            dynamic_axes={k: {0: "batch"} for k in ["pixels", *names]},
            dynamo=False,
            opset_version=18,
        )


def fixtures(path, c):
    with np.load(path, allow_pickle=False) as f:
        x = f["pixels"]
        if x.dtype != c.dtype or x.shape[1:] != (len(c.bands), *c.size) or not len(x):
            raise ValueError("bad fixture")
        mask = f.get("valid", np.ones((len(x), *c.size), bool))
        if mask.shape != (len(x), *c.size) or mask.dtype != bool:
            raise ValueError("bad masks")
        return [Tile(a, b) for a, b in zip(x, mask, strict=True)], f.get("labels")


def measure(e, tiles, n, repeat=3):
    times = []
    results = []
    for j in range(repeat):
        for i in range(0, len(tiles), n):
            group = tiles[i : i + n]
            start = time.perf_counter()
            x = np.stack([e.model.preprocess(t) for t in group])
            preds = [
                e.model.postprocess(y, t) for y, t in zip(e.run(x), group, strict=True)
            ]
            json.dumps(preds, allow_nan=False)
            times.append(time.perf_counter() - start)
            if j == 0:
                results.extend(preds)
    return results, dict(
        tiles_s=repeat * len(tiles) / sum(times),
        p95_ms=float(np.percentile(times, 95) * 1000),
    )


def gate(model, ref, pred, labels, drop):
    if not hasattr(model, "evaluate"):
        if drop:
            raise ValueError("max_drop requires evaluate(predictions,labels)")
        if ref != pred:
            raise ValueError("output mismatch")
        return {}
    baseline = model.evaluate(ref, labels)
    scores = model.evaluate(pred, labels)
    if not baseline or baseline.keys() != scores.keys():
        raise ValueError("missing metrics")
    for k, v in scores.items():
        if not (
            0 <= v <= 1 and 0 <= baseline[k] <= 1 and baseline[k] - v <= drop + 1e-12
        ):
            raise ValueError(f"quality gate: {k}")
    return scores


def optimize(c, tune, holdout, dest):
    d = Path(dest)
    d.mkdir(exist_ok=False)

    def digest(path):
        with open(path, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    if digest(tune) == digest(holdout):
        raise ValueError("identical splits")
    tiles, labels = fixtures(tune, c)
    ref_engine = Engine(c)
    ref_engine.warm()
    ref, _ = measure(ref_engine, tiles, 1, 1)
    evaluator = ref_engine.model
    del ref_engine
    engines = [c]
    report = []
    if c.engine == "torch":
        if c.device == "cpu" or gpu_info(c) >= (8, 0):
            engines.append(c.model_copy(update=dict(engine="compile")))
        if c.device == "cuda" and c.precision == "fp32":
            for prec in ["fp16", "bf16"] if gpu_info(c) >= (8, 0) else ["fp16"]:
                engines.append(c.model_copy(update={"precision": prec}))
        if c.device == "cpu":
            try:
                target = d / "model.onnx"
                export(c, np.stack([evaluator.preprocess(tiles[0])]), target)
                engines.append(
                    c.model_copy(update=dict(engine="onnx", weights=str(target)))
                )
            except Exception as ex:
                report.append(dict(engine="export", error=str(ex)))
    if c.device == "cpu" and not c.cpu_threads:
        for cfg in engines.copy():
            if cfg.engine in ("torch", "onnx"):
                engines.extend(
                    cfg.model_copy(update={"cpu_threads": n})
                    for n in (1, 2, 4)
                    if n < threads(cfg)
                )
    choices = []
    for cfg in engines:
        for n in sorted({1, c.batch, *[v for v in [2, 4, 8, 16, 32] if v <= c.batch]}):
            if n > len(tiles):
                continue
            candidate = cfg.model_copy(update={"batch": n})
            row = dict(
                engine=cfg.engine,
                device=cfg.device,
                hardware=__import__("torch").cuda.get_device_name()
                if cfg.device == "cuda" and cfg.engine in ("torch", "compile")
                else cfg.device,
                batch=n,
                precision=cfg.precision,
                threads=threads(cfg),
            )
            report.append(row)
            try:
                e = Engine(candidate)
                e.warm()
                if cfg.device == "cuda" and cfg.engine in ("torch", "compile"):
                    import torch

                    torch.cuda.reset_peak_memory_stats()
                pred, stats = measure(e, tiles, n)
                if cfg.device == "cuda" and cfg.engine in ("torch", "compile"):
                    row["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
                row.update(stats)
                row["quality"] = gate(evaluator, ref, pred, labels, c.max_drop)
                if stats["p95_ms"] > c.p95_ms:
                    raise ValueError("slow")
                choices.append((stats["tiles_s"], candidate))
            except Exception as ex:
                row["error"] = str(ex)
            finally:
                e = None
    (d / "trials.json").write_text(json.dumps(report, indent=2))
    if not choices:
        raise ValueError("no passing configuration")
    _, winner = max(choices, key=lambda item: item[0])
    final, truth = fixtures(holdout, c)
    gold, _ = measure(Engine(c), final, 1, 1)
    e = Engine(winner)
    e.warm()
    pred, stats = measure(e, final, winner.batch)
    stats["quality"] = gate(evaluator, gold, pred, truth, c.max_drop)
    if stats["p95_ms"] > c.p95_ms:
        raise ValueError("holdout latency")
    stats.update(tune=digest(tune), holdout=digest(holdout))
    if winner.weights:
        stats["weights"] = digest(winner.weights)
    (d / "holdout.json").write_text(json.dumps(stats, indent=2))
    (d / "axicon.yaml").write_text(yaml.safe_dump(winner.model_dump(mode="json")))
    return winner
