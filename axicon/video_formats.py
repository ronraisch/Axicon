"""Single-file discovery and deterministic offline replay. PyAV probes the bytes."""

from pathlib import Path

VIDEO_SUFFIXES = (
    ".mp4",
    ".m4v",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".ts",
    ".mts",
    ".m2ts",
    ".mpg",
    ".mpeg",
    ".mxf",
    ".flv",
    ".wmv",
    ".asf",
    ".ogv",
    ".3gp",
    ".3g2",
    ".mjpeg",
    ".mjpg",
    ".vob",
    ".f4v",
    ".h264",
    ".h265",
    ".hevc",
    ".ivf",
)


def recording(root):
    matches = [
        p
        for p in Path(root).iterdir()
        if p.stem == "video"
        and p.suffix.lower() in VIDEO_SUFFIXES
        and p.is_file()
        and not p.is_symlink()
    ]
    if len(matches) != 1:
        raise ValueError(
            "Provide exactly one local video.<extension> in the replay directory"
        )
    return matches[0]


def video_stream(container):
    for stream in container.streams.video:
        if not stream.disposition & 0x400:  # FFmpeg AV_DISPOSITION_ATTACHED_PIC
            return stream
    raise ValueError("No video stream found (cover art is not a video)")
