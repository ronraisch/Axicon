import asyncio
import json

import numpy as np
import pytest

av = pytest.importorskip("av")
from axicon import Config, StatefulVideoModel
from axicon.video import video_app
from axicon.video_io import frames
from axicon.video_runtime import Runner
from axicon.video_tune import Search, optimize_video


class Model(StatefulVideoModel):
    def predict_batch(self, x):
        return {"value": x.mean(axis=tuple(range(1, x.ndim)))}

    def consume(self, outputs, f, state):
        state["seen"] = state.get("seen", 0) + 1
        return {
            "seen": state["seen"],
            "value": float(outputs["value"]),
            "event": "alarm" if 3 <= f.index <= 5 else None,
        }


def head(raw, f):
    return f.index


@pytest.fixture
def cfg(tmp_path):
    path = tmp_path / "frames.mp4"
    with av.open(str(path), "w") as dst:
        st = dst.add_stream("mpeg4", rate=10)
        st.width, st.height = 64, 48
        st.pix_fmt = "yuv420p"
        for i in range(20):
            f = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), i * 10, np.uint8), format="rgb24"
            )
            for p in st.encode(f):
                dst.mux(p)
        for p in st.encode():
            dst.mux(p)
    return Config(
        name="test",
        version="1",
        entrypoint=__name__ + ":Model",
        batch=4,
        size=(32, 32),
        sources={},
        video={"streams": {"a": {"uri": str(path)}, "b": {"uri": str(path)}}},
    )


def run(c):
    rows = []

    async def emit(r):
        rows.append(r)

    summary = asyncio.run(Runner(c, emit).run())
    return [r for r in rows if "result" in r], summary


def test_batch_state(cfg):
    cfg.video.heads = {"shared": __name__ + ":head"}
    rows, stats = run(cfg)
    assert stats["frames"] == 40
    for k in ["a", "b"]:
        seq = [r for r in rows if r["stream"] == k]
        assert [r["index"] for r in seq] == list(range(20))
        assert [r["result"]["seen"] for r in seq] == list(range(1, 21))
        assert seq[3]["result"]["heads"]["shared"] == 3


def test_sync(cfg):
    cfg.video.sync_ms = 2
    cfg.video.streams["b"].offset = 0.2
    rows, _ = run(cfg)
    assert len(rows) == 36
    for a, b in zip(rows[::2], rows[1::2]):
        assert a["timestamp"] == pytest.approx(b["timestamp"])


def test_windows(cfg):
    cfg.video.window = 3
    cfg.video.stride = 2
    rows, _ = run(cfg)
    assert [r["index"] for r in rows if r["stream"] == "a"] == list(range(2, 20, 2))


def test_seek_roi(cfg):
    cfg.video.streams["a"].start = 0.6
    cfg.video.streams["a"].roi = (2, 4, 16, 20)
    first = next(frames(cfg, "a", 0))
    assert first.origin == (2, 4) and first.timestamp == pytest.approx(0.6)
    assert first.pixels.shape == (3, 32, 32)


@pytest.mark.parametrize(
    "policy",
    ["fixed_fps", "motion_based", "adaptive", "adaptive_motion", "latest", "deadline"],
)
def test_sampling(cfg, policy):
    cfg.video.policy = policy
    cfg.video.fps = 5
    rows, summary = run(cfg)
    assert 0 < len(rows) <= 40
    if policy == "fixed_fps":
        assert len(rows) == 20
    assert summary["streams"]["a"]["counts"]["decoded"] == 20


def test_clip_checkpoint(cfg, tmp_path):
    cfg.video.clips_dir = str(tmp_path / "clips")
    cfg.video.checkpoint_dir = str(tmp_path / "state")
    run(cfg)
    files = list((tmp_path / "clips").glob("*.mp4"))
    assert len(files) == 2
    with av.open(str(files[0])) as clip:
        assert len(list(clip.decode(video=0))) >= 6
    rows, _ = run(cfg)
    assert rows[0]["result"]["seen"] == 21


def test_tune(cfg, tmp_path):
    search = Search(batches=[2], buffers=[2], copies=[1, 2], repeats=1, frames=10)
    folder = tmp_path / "artifact"
    asyncio.run(optimize_video(cfg, search, folder))
    assert (folder / "axicon.yaml").exists()
    trials = json.loads((folder / "trials.json").read_text())
    assert all("median_fps" in t for t in trials)
    assert trials[1]["streams"] == 4


def test_live_recovery(cfg):
    cfg.video.mode = "live"
    cfg.video.max_frames = 23
    cfg.video.reconnects = 1
    rows, stats = run(cfg)
    assert stats["frames"] == 46
    for key in cfg.video.streams:
        assert stats["streams"][key]["counts"]["reconnect"] == 1
        assert [r for r in rows if r["stream"] == key][-1]["result"]["seen"] == 3


def test_monitor(cfg):
    import time

    from fastapi.testclient import TestClient

    from axicon.deploy import resources

    with TestClient(video_app(cfg)) as client:
        for i in range(100):
            data = client.get("/status").json()
            if data["summary"] and not data["running"]:
                break
            time.sleep(0.02)
        assert data["summary"]["frames"] == 40
        assert "axicon_video_frames_total" in client.get("/metrics").text
        assert client.get("/").status_code == 200
    assert "AxiconStreamStale" in json.dumps(list(resources(cfg, "test")))


@pytest.mark.parametrize("kind", ["byte", "bot"])
def test_track(kind):
    pytest.importorskip("trackers")
    from axicon.video_io import Frame
    from axicon.video_state import tracker, tracks

    engine = tracker(kind, 10)
    for i in range(5):
        f = Frame("a", i, i / 10, np.zeros((3, 256, 256), np.uint8), i, "0.1", 10)
        out = tracks(
            engine, f, [{"xyxy": [10, 10, 100, 100], "class_id": 0, "score": 0.98}]
        )
    assert out[0]["track_id"] >= 0


def test_torchcodec(cfg):
    pytest.importorskip("torchcodec")
    cfg.video.decoder = "torchcodec"
    assert run(cfg)[1]["frames"] == 40


def test_real_torch_video(cfg, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from axicon.starter import init

    monkeypatch.chdir(tmp_path)
    init("starter", "torch", True)
    monkeypatch.setenv("CAMERA_1", cfg.video.streams["a"].uri)
    import subprocess

    proc = subprocess.run(
        ["axicon", "video"], cwd="starter", check=True, capture_output=True, text=True
    )
    assert json.loads(proc.stdout)["frames"] == 20


def test_strict_quality_gate(cfg, tmp_path):
    from axicon.video_tune import check

    with pytest.raises(ValueError, match="output parity"):
        check(
            cfg,
            Search(),
            {"a": [{"stream": "a", "index": 1}]},
            {"a": [{"stream": "a", "index": 3}]},
            1,
            None,
        )


def test_event_and_dedup(cfg):
    from axicon.video_io import Frame
    from axicon.video_state import Events

    state = Events(cfg.video, "a")
    for i in range(4):
        assert not state.update(Frame("a", i, i / 10, None, i, "0.1", 10), "active")
    assert state.flush() == {"label": "active", "start": 0, "end": 0.3}


def test_plugin_and_dedup(cfg, monkeypatch):
    import sys

    from axicon.video_io import Frame

    def blocks(c, key, epoch):
        for i in range(10):
            yield Frame(key, i, i / 10, np.zeros((3, 32, 32), np.uint8), i, "1/10", 10)

    monkeypatch.setattr(sys.modules[__name__], "blocks", blocks, raising=False)
    cfg.video.deduplicate = True
    for source in cfg.video.streams.values():
        source.uri = "plugin:" + __name__ + ":blocks"
    rows, stats = run(cfg)
    assert len(rows) == 2
    assert stats["streams"]["a"]["counts"]["duplicate"] == 9


def test_package(cfg, tmp_path, monkeypatch):
    from axicon.package import package

    monkeypatch.chdir(tmp_path)
    cfg.entrypoint = "demo:Model"
    (tmp_path / "demo.py").write_text("class Model: pass")
    package(cfg, "out", [])
    assert "axicon-serving[video]" in (tmp_path / "out/requirements.txt").read_text()


def test_paced_optimization_and_quality(cfg, tmp_path, monkeypatch):
    import sys

    def evaluate(stream, rows, labels):
        return {"coverage": sum("index" in r for r in rows) / 4}

    monkeypatch.setattr(sys.modules[__name__], "evaluate", evaluate, raising=False)
    cfg.video.mode = "paced"
    search = Search(
        frames=4,
        buffers=[2],
        batches=[2],
        repeats=1,
        rates=[5, 10],
        evaluator=__name__ + ":evaluate",
        min_realtime=0.1,
    )
    asyncio.run(optimize_video(cfg, search, tmp_path / "release"))
    rows = json.loads((tmp_path / "release/trials.json").read_text())
    assert "quality gate" in rows[0]["rejected"]
    assert rows[1]["quality"]["a"]["coverage"] == 1


def test_report_escapes_plugin_errors(tmp_path):
    from axicon.video_tune import report

    report(tmp_path, [{"rejected": "<script>alert(1)</script>"}])
    doc = (tmp_path / "report.html").read_text()
    assert "<script>" not in doc and "&lt;script&gt;" in doc


def test_variable_rate_source(cfg, tmp_path):
    from fractions import Fraction

    path = tmp_path / "variable.mp4"
    stamps = [0]
    for step, count in [(40, 25), (200, 5), (20, 50)]:
        for _ in range(count):
            stamps.append(stamps[-1] + step)
    with av.open(str(path), "w") as dst:
        stream = dst.add_stream("mpeg4", rate=25)
        stream.width, stream.height = 64, 48
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        for i, stamp in enumerate(stamps):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), i, np.uint8), format="rgb24"
            )
            frame.pts, frame.time_base = stamp, Fraction(1, 1000)
            for packet in stream.encode(frame):
                dst.mux(packet)
        for packet in stream.encode():
            dst.mux(packet)
    cfg.video.streams["a"].uri = str(path)
    rows, stats = run(cfg)
    seq = [r for r in rows if r["stream"] == "a"]
    assert [r["timestamp"] for r in seq] == pytest.approx(np.array(stamps) / 1000)
    assert [seq[i]["source_fps"] for i in (25, 30, 80)] == pytest.approx([25, 5, 50])
    assert stats["streams"]["b"]["source_fps"] == pytest.approx(10)
    assert [r["delta"] for r in seq[1:]] == pytest.approx(np.diff(stamps) / 1000)
    assert not any(r["estimated_timestamp"] for r in seq)
    cfg.video.policy = "fixed_fps"
    cfg.video.fps = 10
    sampled, _ = run(cfg)
    a = [r for r in sampled if r["stream"] == "a"]
    assert len(a) == 26
    assert a[-1]["delta"] == pytest.approx(0.1)
    assert a[-1]["source_delta"] == pytest.approx(0.02)
    assert a[-1]["source_fps"] == pytest.approx(50)


def test_live_variable_rate_and_gap(cfg, monkeypatch):
    import sys
    from axicon.video_io import Frame

    def irregular(c, key, epoch):
        for i, stamp in enumerate([0, 0.04, 0.04, 0.03, 0.24, 15, 15.02]):
            yield Frame(
                key,
                i,
                stamp,
                np.zeros((3, 32, 32), np.uint8),
                None,
                "seconds",
                30,
                epoch,
            )

    monkeypatch.setattr(sys.modules[__name__], "irregular", irregular, raising=False)
    cfg.video.mode = "live"
    cfg.video.max_frames = 7
    for source in cfg.video.streams.values():
        source.uri = "plugin:" + __name__ + ":irregular"
    rows, stats = run(cfg)
    for key in cfg.video.streams:
        seq = [r for r in rows if r["stream"] == key]
        assert [r["index"] for r in seq] == [0, 1, 4, 5, 6]
        assert seq[2]["source_delta"] == pytest.approx(0.2)
        assert seq[3]["delta"] == 0 and seq[3]["source_fps"] is None
        assert seq[4]["source_fps"] == pytest.approx(50)
        assert stats["streams"][key]["counts"]["out_of_order"] == 2
        assert stats["streams"][key]["counts"]["timestamp_gap"] == 1


@pytest.mark.parametrize("kind", ["byte", "bot"])
def test_motion_and_expiry_by_source_time(kind):
    pytest.importorskip("trackers")
    from axicon.video_io import Frame
    from axicon.video_state import tracker, tracks

    def step(engine, t, detected=True):
        f = Frame("a", 0, t, np.zeros((3, 128, 256), np.uint8), None, "seconds", 10)
        rows = (
            [{"xyxy": [20 + 50 * t, 10, 60 + 50 * t, 70], "score": 0.99, "class_id": 1}]
            if detected
            else []
        )
        return tracks(engine, f, rows)

    def trained():
        engine = tracker(kind, 10, lost_seconds=0.5)
        for t in [0, 0.1, 0.2, 0.3]:
            tid = step(engine, t)[0]["track_id"]
        assert tid >= 0
        return engine, tid

    def displacement(dt):
        engine, _ = trained()
        estimator = engine.tracks[0].state_estimator
        before = float(estimator.state_to_bbox().flatten()[0])
        step(engine, 0.3 + dt, False)
        return float(estimator.state_to_bbox().flatten()[0]) - before

    short = displacement(0.05)
    assert short > 0 and displacement(0.2) == pytest.approx(4 * short, rel=0.02)
    for gap in (0.4, 0.7):
        engine, tid = trained()
        step(engine, 0.35, False)
        result = step(engine, 0.3 + gap)
        assert (result[0]["track_id"] == tid) == (gap < 0.5)
    engine, tid = trained()
    for t in np.arange(0.32, 0.69, 0.02):
        step(engine, float(t), False)
    assert step(engine, 0.7)[0]["track_id"] == tid


@pytest.mark.parametrize(
    "ext,codec",
    [
        ("mp4", "libx264"),
        ("mp4", "libx265"),
        ("mts", "libx264"),
        ("h265", "libx265"),
        ("mpeg", "mpeg2video"),
        ("mjpg", "mjpeg"),
        ("f4v", "libx264"),
        ("webm", "libsvtav1"),
        ("mxf", "mpeg2video"),
        ("h264", "libx264"),
        ("hevc", "libx265"),
        ("asf", "wmv2"),
        ("3g2", "mpeg4"),
        ("vob", "mpeg2video"),
        ("mov", "prores_ks"),
        ("mkv", "ffv1"),
        ("webm", "libvpx-vp9"),
        ("avi", "mjpeg"),
        ("ts", "mpeg2video"),
        ("flv", "flv"),
        ("wmv", "wmv2"),
        ("m4v", "mpeg4"),
        ("3gp", "mpeg4"),
        ("mjpeg", "mjpeg"),
        ("mpg", "mpeg2video"),
        ("m2ts", "libx264"),
        ("ivf", "libvpx"),
    ],
)
def test_video_formats(cfg, tmp_path, ext, codec):
    from axicon.video_formats import recording
    from axicon.registry import media
    from axicon.video_formats import VIDEO_SUFFIXES

    path = tmp_path / ("video." + ext)
    with av.open(
        str(path),
        "w",
        format={
            "m4v": "mp4",
            "m2ts": "mpegts",
            "wmv": "asf",
            "mts": "mpegts",
            "h265": "hevc",
            "mjpg": "mjpeg",
            "f4v": "mp4",
        }.get(ext),
    ) as dst:
        st = dst.add_stream(codec, rate=25)
        if codec == "libx265":
            st.options = {"x265-params": "pools=1:log-level=error"}
        if codec == "libsvtav1":
            st.options = {"preset": "12", "svtav1-params": "lp=2"}
        st.width, st.height = 128, 96
        st.pix_fmt = {"mjpeg": "yuvj420p", "prores_ks": "yuv422p10le"}.get(
            codec, "yuv420p"
        )
        for i in range(8):
            pic = av.VideoFrame.from_ndarray(
                np.full((96, 128, 3), 20 + i * 25, np.uint8), format="rgb24"
            )
            for packet in st.encode(pic):
                dst.mux(packet)
        for packet in st.encode():
            dst.mux(packet)
    assert media([path], tmp_path, VIDEO_SUFFIXES) == [recording(tmp_path)]
    for cam in cfg.video.streams.values():
        cam.uri = str(path)
    rows, stats = run(cfg)
    assert stats["frames"] == 16
    for key in ["a", "b"]:
        selected = [r for r in rows if r["stream"] == key]
        assert np.all(np.diff([r["timestamp"] for r in selected]) > 0)
        assert np.all(np.diff([r["result"]["value"] for r in selected]) > 15)
    if ext == "webm" and codec == "libvpx-vp9":
        from axicon.certify import replay

        cases = [
            dict(index=r["index"], expected=r["result"])
            for r in rows
            if r["stream"] == "a"
        ]
        assert replay(cfg, tmp_path, cases)[0] > 0


def test_video_split_and_ambiguity(tmp_path):
    from axicon.aitune_ci import check_split
    from axicon.video_formats import recording

    tuning = tmp_path / "tuning"
    tuning.mkdir()
    (tmp_path / "video.WebM").write_bytes(b"data")
    (tuning / "video.mp4").write_bytes(b"data")
    with pytest.raises(ValueError, match="same video"):
        check_split(tmp_path, tuning, True)
    (tmp_path / "video.avi").write_bytes(b"other")
    with pytest.raises(ValueError, match="exactly one"):
        recording(tmp_path)
