"""Independent upstream oracles only. This script is never packaged in a component."""

from pathlib import Path
import json, sys, time, subprocess
import numpy as np
import torch
from PIL import Image

torch.set_num_threads(2)
root = Path(sys.argv[1]).resolve()
task = sys.argv[2]
out = Path(sys.argv[3]).resolve()
(out / "r1").mkdir(parents=True, exist_ok=True)
cases = []


def ref(name, h=256, w=384):
    return dict(
        source="local",
        revision="r1",
        image_id=name,
        window=dict(x=0, y=0, width=w, height=h),
    )


def detection(d):
    return [
        {"class_id": int(k), "score": float(p), "xyxy": b.tolist()}
        for k, p, b in zip(d.class_id, d.confidence, d.xyxy, strict=True)
    ]


with torch.inference_mode():
    if task in ("detector", "tracking"):
        from rfdetr import RFDETRNano

        detector = RFDETRNano(
            pretrain_weights=str(root / "rf-detr-nano.pth"), device="cpu"
        )
    if task == "masks":
        from segment_anything import sam_model_registry, SamPredictor

        predictor = SamPredictor(
            sam_model_registry["vit_b"](checkpoint=str(root / "sam_vit_b_01ec64.pth"))
        )
    if task in ("detector", "masks"):
        for i, name in enumerate(["truck", "groceries"]):
            image = np.asarray(
                Image.open(root / (name + ".jpg")).convert("RGB").resize((384, 256))
            )
            Image.fromarray(image).save(out / "r1" / (name + ".png"))
            req = ref(name + ".png")
            if task == "detector":
                start = time.perf_counter()
                d = detector.predict(image.copy(), threshold=0.5)
                expected = {"detections": detection(d)}
            else:
                from pycocotools.mask import encode

                p = (
                    {"points": [[120, 130]], "labels": [1]}
                    if not i
                    else {"box": [50, 40, 300, 200]}
                )
                req["prompt"] = p
                start = time.perf_counter()
                predictor.set_image(image.copy())
                masks, scores, _ = predictor.predict(
                    **(
                        dict(
                            point_coords=np.array(p["points"]),
                            point_labels=np.array(p["labels"]),
                        )
                        if not i
                        else dict(box=np.array(p["box"]))
                    ),
                    multimask_output=False,
                )
                rle = encode(np.asfortranarray(masks[0], dtype=np.uint8))
                rle["counts"] = rle["counts"].decode()
                expected = {"masks": [{"mask": rle, "score": float(scores[0])}]}
            cases.append(
                dict(
                    request=req,
                    expected=expected,
                    ms=(time.perf_counter() - start) * 1000,
                )
            )
    if task == "flow":
        import av
        from torchvision.models.optical_flow import raft_small, Raft_Small_Weights

        net = raft_small(weights=None).eval()
        net.load_state_dict(
            torch.load(root / "flow.pth", map_location="cpu", weights_only=True)
        )
        transform = Raft_Small_Weights.C_T_V2.transforms()
        with av.open(str(root / "people.mp4")) as container:
            images = []
            for i, f in enumerate(container.decode(video=0)):
                if i < 50:
                    continue
                im = f.to_image().resize((384, 216))
                im.save(out / "r1" / f"{i}.png")
                images.append(torch.from_numpy(np.array(im)).permute(2, 0, 1)[None])
                if i == 52:
                    break
        for i in range(2):
            start = time.perf_counter()
            arr = net(*transform(*images[i : i + 2]))[-1][0].permute(1, 2, 0).numpy()
            ms = (time.perf_counter() - start) * 1000
            np.save(out / f"{i}.npy", arr)
            cases.append(
                dict(
                    request=dict(
                        **ref(f"{i + 50}.png", 216), pair=ref(f"{i + 51}.png", 216)
                    ),
                    expected={"flow": f"{i}.npy"},
                    ms=ms,
                )
            )
    if task == "tracking":
        import av
        from trackers import ByteTrackTracker

        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                "4",
                "-i",
                str(root / "people.mp4"),
                "-frames:v",
                "12",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                str(out / "video.mp4"),
            ],
            check=True,
        )
        tracker = ByteTrackTracker(frame_rate=12)
        with av.open(str(out / "video.mp4")) as video:
            for i, frame in enumerate(video.decode(video=0)):
                image = frame.to_ndarray(format="rgb24")
                start = time.perf_counter()
                d = detector.predict(image, threshold=0.3)
                expected = {"detections": detection(d)}
                t = tracker.update(d, frame=image, timestamp=float(frame.time))
                expected["tracks"] = [
                    dict(row, track_id=int(t.tracker_id[j]))
                    for j, row in enumerate(detection(t))
                ]
                cases.append(
                    dict(
                        index=i,
                        expected=expected,
                        ms=(time.perf_counter() - start) * 1000,
                    )
                )
(out / "suite.json").write_text(json.dumps(cases))
print(task, len(cases), [len(r["expected"].get("detections", [])) for r in cases])
