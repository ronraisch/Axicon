"""Per-camera temporal state, tracking and event clips."""

import json
import math
import time
import uuid
from collections import deque
from pathlib import Path

import numpy as np

from . import StatefulVideoModel
from .video_io import stack_batch


def tracker(kind, rate, lost_seconds=1.0):
    from trackers import BoTSORTTracker, ByteTrackTracker

    # The upstream buffer is expressed in 30 Hz units, even for VFR inputs.
    cls = ByteTrackTracker if kind == "byte" else BoTSORTTracker
    return cls(frame_rate=rate, lost_track_buffer=math.ceil(30 * lost_seconds))


def tracks(engine, frame, rows):
    import supervision as sv

    detections = sv.Detections(
        xyxy=np.asarray([r["xyxy"] for r in rows], dtype=np.float32).reshape(-1, 4),
        confidence=np.array([r["score"] for r in rows], dtype=np.float32),
        class_id=np.array([r["class_id"] for r in rows], dtype=int),
    )
    # Keep the nominal rate stable. Both Kalman dt and lost time use source PTS.
    kwargs = {}
    if getattr(engine, "enable_cmc", False):
        kwargs["frame"] = np.ascontiguousarray(frame.rgb()[:, :, ::-1])
    out = engine.update(detections, timestamp=frame.timestamp, **kwargs)
    return [
        {
            "track_id": int(out.tracker_id[i]),
            "xyxy": box.tolist(),
            "class_id": int(out.class_id[i]),
            "score": float(out.confidence[i]),
        }
        for i, box in enumerate(out.xyxy)
    ]


def encode(path, items):
    from fractions import Fraction

    import av

    tmp = path.with_suffix(".part.mp4")
    with av.open(str(tmp), "w") as file:
        stream = file.add_stream("mpeg4", rate=round(max(items[0].fps, 1)))
        h, w = items[0].pixels.shape[-2:]
        stream.width = w + w % 2
        stream.height = h + h % 2
        stream.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        pts = -1
        for f in items:
            rgb = f.rgb()
            if w % 2 or h % 2:
                rgb = np.pad(rgb, ((0, h % 2), (0, w % 2), (0, 0)), mode="edge")
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            pts = max(pts + 1, round((f.timestamp - items[0].timestamp) * 1000))
            frame.pts = pts
            frame.time_base = Fraction(1, 1000)
            for packet in stream.encode(frame):
                file.mux(packet)
        for packet in stream.encode():
            file.mux(packet)
    tmp.replace(path)


class Events:
    def __init__(self, v, key):
        self.v, self.key = v, key
        self.ring = deque(maxlen=v.clip_frames)
        self.open = None
        self.pending = []
        self.last = None

    def flush(self):
        if not self.open:
            return None
        event = self.open
        if self.v.clips_dir:
            path = Path(self.v.clips_dir) / (self.key + "-" + uuid.uuid4().hex + ".mp4")
            path.parent.mkdir(exist_ok=True, parents=True)
            encode(path, self.pending)
            event.update(
                clip=str(path),
                clip_start=self.pending[0].timestamp,
                clip_end=self.pending[-1].timestamp,
            )
        self.open = None
        self.pending = []
        return event

    def update(self, f, tag):
        v = self.v
        done = []
        if self.open and (
            f.timestamp - self.last > max(v.event_gap, v.post_seconds)
            or (tag and tag != self.open["label"])
            or (v.clips_dir and len(self.pending) >= v.clip_frames)
        ):
            done.append(self.flush())
        if tag:
            while self.ring and f.timestamp - self.ring[0].timestamp > v.pre_seconds:
                self.ring.popleft()
            if not self.open:
                self.open = {"label": tag, "start": f.timestamp}
                self.pending = (
                    list(self.ring)[-(v.clip_frames - 1) :] if v.clip_frames > 1 else []
                )
            self.last = self.open["end"] = f.timestamp
        if v.clips_dir:
            if self.open:
                self.pending.append(f)
            self.ring.append(f)
            while self.ring and f.timestamp - self.ring[0].timestamp > v.pre_seconds:
                self.ring.popleft()
        return done


class Session:
    def __init__(self, c, key, model):
        self.c, self.v, self.key, self.model = c, c.video, key, model
        self.prev = None
        self.delivered = None
        self.frames = deque(maxlen=self.v.window)
        self.events = Events(self.v, key)
        self.state = None
        self.tracker = None
        self.count = 0
        self.path = (
            Path(self.v.checkpoint_dir) / (c.name + "-" + key + ".json")
            if self.v.checkpoint_dir
            else None
        )
        self.resume = None
        if self.path and self.path.is_file():
            saved = json.loads(self.path.read_text())
            if (
                saved["version"] == c.version
                and time.time() - saved["wall"] <= self.v.reset_seconds
            ):
                self.resume = saved["state"]

    def save(self):
        if not self.path or self.state is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {"version": self.c.version, "wall": time.time(), "state": self.state},
                allow_nan=False,
            )
        )
        tmp.replace(self.path)

    def prepare(self, f):
        prev = self.prev
        v = self.v
        reset = (
            prev is None
            or f.epoch != prev.epoch
            or f.timestamp - prev.timestamp > v.reset_seconds
        )
        if reset:
            event = self.events.flush()
            self.events.ring.clear()
            self.frames.clear()
            self.delivered = None
            self.count = 0
            if isinstance(self.model, StatefulVideoModel):
                self.state = (
                    self.resume
                    if self.resume is not None
                    else self.model.create_state()
                )
                self.resume = None
            if v.tracker:
                self.tracker = tracker(
                    v.tracker,
                    f.fps if v.policy == "process_all" else v.fps,
                    v.track_lost_seconds,
                )
        else:
            event = None
            f.delta = f.timestamp - prev.timestamp
            f.skipped = max(0, f.index - prev.index - 1)
        self.prev = f
        self.count += 1
        self.frames.append(f)
        if len(self.frames) < v.window or (self.count - v.window) % v.stride:
            return None, event
        if self.delivered is not None:
            f.delta = f.timestamp - self.delivered.timestamp
            f.skipped = max(0, f.index - self.delivered.index - 1)
        else:
            f.delta = 0
            f.skipped = 0
        self.delivered = f
        if hasattr(self.model, "preprocess_window"):
            x = self.model.preprocess_window(tuple(self.frames))
        else:
            xs = [self.model.preprocess(t) for t in self.frames]
            x = xs[0] if v.window == 1 else stack_batch(xs)
        return x, event

    def consume(self, raw, f, heads):
        if isinstance(self.model, StatefulVideoModel):
            out = self.model.consume(raw, f, self.state)
        else:
            out = self.model.postprocess(raw, f)
        if heads:
            out["heads"] = {k: fn(raw, f) for k, fn in heads.items()}
        if self.tracker is not None:
            out["tracks"] = tracks(self.tracker, f, out["detections"])
        if self.path and self.count % self.v.checkpoint_every == 0:
            self.save()
        return out, self.events.update(f, out.get("event"))
