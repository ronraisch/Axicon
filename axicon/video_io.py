"""Decode, seek and emit timestamped frames. URIs are trusted deployment config."""

import os
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import load


@dataclass(slots=True)
class Frame:
    stream: str
    index: int
    timestamp: float
    pixels: Any
    pts: int | None
    time_base: str
    fps: float
    epoch: int = 0
    received: float = 0
    skipped: int = 0
    delta: float = 0
    motion: float = 0
    blur: float = 0
    brightness: float = 0
    origin: tuple = (0, 0)
    original_size: tuple = (0, 0)

    source_delta: float | None = None
    estimated_timestamp: bool = False

    @property
    def valid(self):
        return np.ones(self.pixels.shape[-2:], bool)

    def rgb(self):
        a = self.pixels
        if not isinstance(a, np.ndarray):
            a = a.detach().cpu().numpy()
        return np.ascontiguousarray(a.transpose(1, 2, 0))


def resolve(uri):
    return os.environ[uri[6:]] if uri.startswith("env://") else uri


def decode(c, key, epoch, backend):
    import av
    from av.codec.hwaccel import HWAccel

    v = c.video
    cam = v.streams[key]
    uri = resolve(cam.uri)
    if uri.startswith("plugin:"):
        yield from load(uri[7:])(c, key, epoch)
        return
    if backend == "torchcodec":
        import torch.nn.functional as F
        from torchcodec.decoders import VideoDecoder

        decoder = VideoDecoder(
            uri, device=c.device, num_ffmpeg_threads=v.decode_threads
        )
        rate = decoder.metadata.average_fps or v.fps
        for i in range(len(decoder)):
            f = decoder.get_frame_at(i)
            if f.pts_seconds < cam.start:
                continue
            x = f.data
            size = tuple(x.shape[-2:])
            a, b, w, h = cam.roi or (0, 0, size[1], size[0])
            if a + w > size[1] or b + h > size[0]:
                raise ValueError("ROI exceeds input")
            x = x[:, b : b + h, a : a + w]
            if tuple(x.shape[-2:]) != c.size:
                x = F.interpolate(
                    x[None], size=c.size, mode="bilinear", align_corners=False
                )[0]
            if c.device == "cpu":
                x = x.numpy()
            yield Frame(
                key,
                i,
                f.pts_seconds + cam.offset,
                x,
                None,
                "seconds",
                rate,
                epoch,
                origin=(a, b),
                original_size=size,
            )
        return
    with ExitStack() as stack:
        if uri.startswith("s3://"):
            import fsspec

            uri = stack.enter_context(
                fsspec.open(uri, "rb", default_block_size=8 << 20)
            )
        opts = (
            {"rtsp_transport": "tcp"}
            if isinstance(uri, str) and uri.startswith(("rtsp:", "rtsps:"))
            else {}
        )
        hw = (
            HWAccel("cuda", allow_software_fallback=False)
            if backend == "nvdec"
            else None
        )
        container = stack.enter_context(
            av.open(uri, timeout=(c.timeout, v.stale_seconds), options=opts, hwaccel=hw)
        )
        from .video_formats import video_stream

        stream = video_stream(container)
        stream.thread_count = v.decode_threads
        if backend == "nvdec" and not stream.codec_context.is_hwaccel:
            raise RuntimeError("NVDEC unavailable")
        rate = float(stream.average_rate or v.fps)
        start = float((stream.start_time or 0) * stream.time_base)
        if cam.start:
            container.seek(
                int((cam.start + start) / stream.time_base),
                stream=stream,
                backward=True,
            )
        last = None
        for i, f in enumerate(container.decode(stream)):
            stamp = (
                float(f.pts * f.time_base) - start
                if f.pts is not None
                else (last + 1 / rate if last is not None else 0)
            )
            last = stamp
            if stamp + 1e-8 < cam.start:
                continue
            a, b, w, h = cam.roi or (0, 0, f.width, f.height)
            if a + w > f.width or b + h > f.height:
                raise ValueError("ROI exceeds input")
            if cam.roi:
                import cv2

                rgb = cv2.resize(
                    f.to_ndarray(format="rgb24")[b : b + h, a : a + w],
                    c.size[::-1],
                    interpolation=cv2.INTER_AREA,
                )
            else:
                rgb = f.reformat(
                    width=c.size[1], height=c.size[0], format="rgb24"
                ).to_ndarray()
            yield Frame(
                key,
                i,
                stamp + cam.offset,
                rgb.transpose(2, 0, 1),
                f.pts,
                str(f.time_base),
                rate,
                epoch,
                origin=(a, b),
                original_size=(f.height, f.width),
                estimated_timestamp=f.pts is None,
            )


def frames(c, key, epoch):
    backend = c.video.decoder
    if backend == "auto" and c.device == "cuda":
        it = decode(c, key, epoch, "nvdec")
        try:
            first = next(it)
        except (RuntimeError, OSError, ValueError, StopIteration):
            it.close()
        else:
            yield first
            yield from it
            return
    yield from decode(c, key, epoch, "cpu" if backend == "auto" else backend)


def features(f, previous):
    import cv2

    if isinstance(f.pixels, np.ndarray):
        grey = cv2.cvtColor(
            cv2.resize(f.pixels.transpose(1, 2, 0), (64, 36)), cv2.COLOR_RGB2GRAY
        )
    else:
        import torch.nn.functional as F

        grey = (
            F.interpolate(f.pixels[None].float(), (36, 64), mode="nearest")[0]
            .mean(0)
            .byte()
            .cpu()
            .numpy()
        )
    f.motion = (
        float(cv2.absdiff(previous, grey).mean()) if previous is not None else 255.0
    )
    f.blur = float(cv2.Laplacian(grey, cv2.CV_32F).var())
    f.brightness = float(grey.mean())
    return grey


def stack_batch(xs):
    if isinstance(xs[0], np.ndarray):
        return np.stack(xs)
    import torch

    return torch.stack(xs)
