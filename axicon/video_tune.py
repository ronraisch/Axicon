"""Constrained replay search. Never sample a live endpoint for tuning."""

import json
import math
from pathlib import Path

import numpy as np
import yaml
from jinja2 import Environment
from pydantic import Field

from . import Config, PositiveInt, Strict, load
from .video_io import resolve
from .video_runtime import Runner


class Search(Strict):
    batches: list[PositiveInt] = Field(default_factory=list)
    buffers: list[PositiveInt] = Field(default_factory=list)
    decoders: list[str] = Field(default_factory=list)
    rates: list[float] = Field(default_factory=list)
    copies: list[PositiveInt] = Field(default_factory=lambda: [1])
    threads: list[PositiveInt] = Field(default_factory=list)
    engines: list[str] = Field(default_factory=list)
    repeats: PositiveInt = 2
    trials: PositiveInt = 24
    frames: PositiveInt = 120
    evaluator: str | None = None
    labels: str | None = None
    holdout: str | None = None
    holdout_labels: str | None = None
    seed: int = 42
    min_realtime: float = 0.95


def expand(c, options, n):
    data = c.model_dump()
    data.update(batch=options["batch"], engine=options["engine"])
    v = data["video"]
    v.update(
        decoder=options["decoder"],
        buffer=options["buffer"],
        decode_threads=options["threads"],
        max_frames=n,
        checkpoint_dir=None,
        clips_dir=None,
        sink=None,
    )
    if options["rate"]:
        v.update(
            fps=options["rate"],
            policy="fixed_fps",
            min_fps=min(v["min_fps"], options["rate"]),
        )
    v["streams"] = {
        (k if i == 0 else f"{k}_{i}"): cam
        for k, cam in v["streams"].items()
        for i in range(options["copies"])
    }
    if len(v["streams"]) != len(c.video.streams) * options["copies"]:
        raise ValueError("stream name collision")
    return Config.model_validate(data)


async def replay(c):
    if c.video.mode == "live":
        raise ValueError("use recordings for video search")
    rows = {k: [] for k in c.video.streams}

    async def emit(row):
        rows[row["stream"]].append(row)

    stats = await Runner(c, emit).run()
    if not all(s["counts"].get("inferred") for s in stats["streams"].values()):
        raise ValueError("no results for a stream")
    return rows, stats


def check(c, search, gold, rows, copies, labels):
    expected = {}
    for k, seq in gold.items():
        for i in range(copies):
            name = k if i == 0 else f"{k}_{i}"
            expected[name] = [dict(row, stream=name) for row in seq]
    if not search.evaluator:
        if expected != rows:
            raise ValueError("output parity")
        return {}
    evaluate = load(search.evaluator)
    scores = {}
    for k, v in gold.items():
        base = evaluate(k, v, labels)
        for i in range(copies):
            name = k if i == 0 else f"{k}_{i}"
            score = evaluate(k, rows[name], labels)
            if not base or base.keys() != score.keys():
                raise ValueError("missing quality metrics")
            for metric, value in score.items():
                if not (
                    0 <= value <= 1
                    and 0 <= base[metric] <= 1
                    and base[metric] - value <= c.max_drop + 1e-12
                ):
                    raise ValueError(f"quality gate: {name}/{metric}")
            scores[name] = score
    return scores


async def reference(c, s):
    base = c.model_copy(deep=True)
    base.video.max_frames = s.frames
    base.video.mode = "offline"
    base.video.policy = "process_all" if s.rates else base.video.policy
    base.video.fast_model = None
    base.video.checkpoint_dir = None
    base.video.clips_dir = None
    base.video.sink = None
    return (await replay(base))[0]


async def assess(c, s, opts, gold, labels):
    model = expand(c, opts, s.frames)
    samples = []
    worst = 0
    for _ in range(s.repeats):
        rows, stats = await replay(model)
        scores = check(c, s, gold, rows, opts["copies"], labels)
        worst = max(worst, max(item["p95_ms"] for item in stats["streams"].values()))
        if worst > model.video.latency_ms:
            raise ValueError("latency gate")
        if model.video.mode == "paced":
            for seq in rows.values():
                stamps = [r["timestamp"] for r in seq if "index" in r]
                if (max(stamps) - min(stamps)) / stats["seconds"] < s.min_realtime:
                    raise ValueError("realtime gate")
        samples.append(stats["fps"])
    return {
        "median_fps": float(np.median(samples)),
        "worst_p95_ms": worst,
        "streams": len(rows),
        "quality": scores,
    }


def report(d, rows):
    (d / "trials.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    fields = list(dict.fromkeys(k for r in rows for k in r))
    template = Environment(autoescape=True).from_string("""
<!doctype html><meta charset="utf-8"><title>Axicon video</title>
<style>body{font:16px system-ui;margin:4%;color:#153147}table{border-collapse:collapse}
th{background:#153147;color:white}td,th{padding:10px;text-align:left}
tr:nth-child(even){background:#dfefec}.failed{color:#982a18}</style>
<h1>Video replay trials</h1>
<p>Aggregate frames per second and worst per-stream P95 after decode.
Rejected trials include the gate that failed.</p>
<table><thead><tr>{% for k in fields %}<th>{{ k }}</th>{% endfor %}</tr></thead>
<tbody>{% for row in rows %}<tr class="{{ 'failed' if 'rejected' in row else '' }}">
{% for k in fields %}<td>{{ row.get(k, '') }}</td>{% endfor %}
</tr>{% endfor %}</tbody></table>""")
    (d / "report.html").write_text(
        template.render(fields=fields, rows=rows), encoding="utf8"
    )


def decoders(c, s):
    if s.decoders:
        return s.decoders
    if c.video.decoder != "auto":
        return [c.video.decoder]
    return ["cpu", "nvdec"] if c.device == "cuda" else ["cpu"]


async def optimize_video(c, s, dest):
    v = c.video
    if not v or v.mode == "live":
        raise ValueError("provide offline or paced video config")
    if s.min_realtime <= 0 or s.min_realtime > 1:
        raise ValueError("min_realtime must be in (0,1]")
    if any(r <= 0 for r in s.rates):
        raise ValueError("fps must be positive")
    if s.rates and not s.evaluator:
        raise ValueError("sampling requires an evaluator")
    d = Path(dest)
    d.mkdir(parents=True, exist_ok=False)
    gold = await reference(c, s)
    axes = {
        "batch": s.batches or sorted({1, c.batch}),
        "buffer": s.buffers or sorted({2, v.buffer}),
        "decoder": decoders(c, s),
        "rate": s.rates or [None],
        "copies": s.copies,
        "threads": s.threads or [v.decode_threads],
        "engine": s.engines or [c.engine],
    }
    rows = []
    choices = []
    import optuna

    total = math.prod(map(len, axes.values()))
    grid = total <= s.trials
    sampler = (
        optuna.samplers.GridSampler(axes, seed=s.seed)
        if grid
        else optuna.samplers.TPESampler(seed=s.seed, n_startup_trials=min(5, s.trials))
    )
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def trial_run(trial):
        opts = {k: trial.suggest_categorical(k, v) for k, v in axes.items()}
        row = opts.copy()
        row.update(device=c.device, trial=trial.number)
        try:
            if opts["batch"] > c.capacity or (
                opts["engine"] == "triton" and opts["batch"] != 1
            ):
                raise ValueError("invalid batch")
            row.update(
                asyncio.run_coroutine_threadsafe(
                    assess(c, s, opts, gold, s.labels), loop
                ).result()
            )
            score = (
                (row["streams"], -row["worst_p95_ms"])
                if v.mode == "paced"
                else (row["median_fps"], -row["worst_p95_ms"])
            )
            choices.append((score, opts))
        except Exception as exc:  # noqa: BLE001 - isolate failed model plugins per trial
            row["rejected"] = (
                str(exc)
                if type(exc) is ValueError and "://" not in str(exc)
                else type(exc).__name__
            )
        rows.append(row)
        report(
            d, sorted(rows, key=lambda r: tuple(v.index(r[k]) for k, v in axes.items()))
        )
        if "rejected" in row:
            raise optuna.TrialPruned()
        return (
            row["streams"] - row["worst_p95_ms"] / (1 + v.latency_ms)
            if v.mode == "paced"
            else row["median_fps"]
        )

    # Optuna's synchronous objective runs in a worker. Replay on this event loop.
    import asyncio

    loop = asyncio.get_running_loop()
    await asyncio.to_thread(study.optimize, trial_run, n_trials=min(s.trials, total))
    if not choices:
        raise ValueError("no passing trial")
    opts = max(choices, key=lambda x: x[0])[1]
    if s.holdout:
        other = Config.model_validate(yaml.safe_load(Path(s.holdout).read_text()))
        if other.video.mode == "live":
            raise ValueError("holdout must be a recording")
        if {resolve(cam.uri) for cam in other.video.streams.values()} & {
            resolve(cam.uri) for cam in v.streams.values()
        }:
            raise ValueError("overlapping holdout sources")
        held = c.model_copy(deep=True)
        held.video.streams = other.video.streams
        result = await assess(held, s, opts, await reference(held, s), s.holdout_labels)
        (d / "holdout.json").write_text(json.dumps(result, indent=2))
    winner = expand(c, {**opts, "copies": 1}, v.max_frames)
    winner.video.sink = v.sink
    winner.video.clips_dir = v.clips_dir
    winner.video.checkpoint_dir = v.checkpoint_dir
    (d / "axicon.yaml").write_text(
        yaml.safe_dump(winner.model_dump(mode="json", exclude_none=True))
    )
    from .lab import provenance, record

    evidence = json.loads((d / "holdout.json").read_text()) if s.holdout else {}
    record(
        d,
        dict(
            name=c.name,
            status="Holdout passed" if s.holdout else "Replay only",
            selected=opts,
            holdout=evidence,
            environment=provenance(
                c, [c.weights, c.entrypoint.split(":")[0] + ".py", d / "axicon.yaml"]
            ),
            seed=s.seed,
        ),
        rows,
    )
    print(
        json.dumps(
            {"selected": opts, "holdout_checked": bool(s.holdout), "mode": v.mode}
        )
    )
