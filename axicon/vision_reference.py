"""Independent direct-library replay for registered weight contracts."""

import json
import shutil
import time
from pathlib import Path


def capture_registered(p, root):
    import numpy as np
    import torch

    if p.get("reference_root"):
        import sys

        sys.path.insert(0, p["reference_root"])
    import inspect

    from PIL import Image
    from pycocotools.mask import encode
    from torchvision import models

    builder = models.get_model_builder(p["source"].split(":")[1])
    kwargs = {"weights": None}
    if "weights_backbone" in inspect.signature(builder).parameters:
        kwargs["weights_backbone"] = None
    model = builder(**kwargs)
    model.load_state_dict(
        torch.load(p["weights"], map_location="cpu", weights_only=True)
    )
    model.eval().to(p["device"])
    transform = models.get_model_weights(builder).DEFAULT.transforms()
    (root / "r1").mkdir(parents=True)
    cases = []

    def save_frame(im, i):
        im.save(root / f"r1/{i}.png")
        return dict(
            source="local",
            revision="r1",
            image_id=f"{i}.png",
            window=dict(x=0, y=0, width=im.width, height=im.height),
        )

    def mask(m):
        r = encode(np.asfortranarray(m.cpu().numpy(), dtype=np.uint8))
        r["counts"] = r["counts"].decode()
        return r

    def tensor(im):
        return torch.from_numpy(np.array(im)).permute(2, 0, 1)[None].to(p["device"])

    def predict(im):
        y = model(transform(tensor(im)))
        if isinstance(y, dict):
            labels = torch.nn.functional.interpolate(
                y["out"],
                size=(im.height, im.width),
                mode="bilinear",
                align_corners=False,
            )[0].argmax(0)
            return {
                "masks": [
                    dict(class_id=int(k), mask=mask(labels == k))
                    for k in labels.unique()
                ]
            }
        o = y[0]
        rows = []
        for i, score in enumerate(o["scores"]):
            if score < p["threshold"]:
                continue
            row = dict(
                class_id=int(o["labels"][i]),
                xyxy=o["boxes"][i].tolist(),
                score=float(score),
            )
            if p["task"] == "segmentation":
                row["mask"] = mask(o["masks"][i, 0] > 0.5)
            rows.append(row)
        return {"detections": rows}

    def record(expected, start, **kw):
        cases.append(
            dict(**kw, expected=expected, ms=(time.perf_counter() - start) * 1000)
        )

    with torch.inference_mode():
        if p["task"] in ("dense", "tracking"):
            from itertools import islice

            import av

            dense = p["task"] == "dense"
            video = Path(p["sample"])
            if not dense:
                import supervision as sv
                from trackers import ByteTrackTracker

                video = Path(
                    shutil.copyfile(video, root / ("video" + video.suffix.lower()))
                )
            from .video_formats import video_stream

            with av.open(str(video)) as stream:
                source = video_stream(stream)
                if not dense:
                    rate = float(source.average_rate or 10)
                    tracker = ByteTrackTracker(frame_rate=rate)
                    start_pts = float((source.start_time or 0) * source.time_base)
                    stamp = -1 / rate
                prev = last = None
                for i, f in enumerate(
                    islice(stream.decode(source), 3 if dense else 12)
                ):
                    im = f.to_image()
                    if dense:
                        im = im.resize((384, 216))
                        req = save_frame(im, i)
                        if i:
                            start = time.perf_counter()
                            out = model(*transform(tensor(prev), tensor(im)))[-1][0]
                            arr = out.permute(1, 2, 0).cpu().numpy()
                            elapsed = time.perf_counter() - start
                            np.save(root / f"{i}.npy", arr)
                            cases.append(
                                dict(
                                    request=dict(last, pair=req),
                                    expected=dict(flow=f"{i}.npy"),
                                    ms=1000 * elapsed,
                                )
                            )
                        prev, last = im, req
                    else:
                        start = time.perf_counter()
                        result = predict(im)
                        rows = result["detections"]
                        d = sv.Detections(
                            xyxy=np.asarray(
                                [r["xyxy"] for r in rows], dtype=np.float32
                            ).reshape(-1, 4),
                            confidence=np.array(
                                [r["score"] for r in rows], dtype=np.float32
                            ),
                            class_id=np.array([r["class_id"] for r in rows], dtype=int),
                        )
                        stamp = (
                            float(f.time) - start_pts
                            if f.pts is not None
                            else stamp + 1 / rate
                        )
                        tr = tracker.update(d, frame=np.asarray(im), timestamp=stamp)
                        result["tracks"] = [
                            dict(
                                track_id=int(tr.tracker_id[j]),
                                xyxy=b.tolist(),
                                class_id=int(tr.class_id[j]),
                                score=float(tr.confidence[j]),
                            )
                            for j, b in enumerate(tr.xyxy)
                        ]
                        record(result, start, index=i, size=[im.height, im.width])
            if not dense and not any(x["expected"]["tracks"] for x in cases):
                raise ValueError("No tracks. Select a representative clip")
        else:
            im = Image.open(p["sample"]).convert("RGB")
            req = save_frame(im, 0)
            start = time.perf_counter()
            result = predict(im)
            if not any(result.values()):
                raise ValueError("Empty baseline")
            record(result, start, request=req)
    import sys

    modules = {
        name: str(Path(sys.modules[name].__file__).resolve())
        for name in [builder.__module__, "trackers"]
        if name in sys.modules
    }
    if p.get("reference_root") and not any(
        Path(f).is_relative_to(p["reference_root"]) for f in modules.values()
    ):
        raise ValueError("Checkout was not used for the reference")
    (root / "runtime.json").write_text(json.dumps(modules, indent=2))
    (root / "suite.json").write_text(json.dumps(cases, allow_nan=False))
