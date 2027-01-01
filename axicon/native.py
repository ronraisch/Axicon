"""Task protocols for inference packages. No model names or vendor import paths."""

import base64
import inspect
import zlib
from importlib import import_module

import numpy as np
from . import Prompt, VisionModel
from .hardware import threads


def mask_rle(mask):
    from pycocotools.mask import encode

    out = encode(np.asfortranarray(mask, dtype=np.uint8))
    out["counts"] = out["counts"].decode("ascii")
    return out


def array(t):
    if hasattr(t, "detach"):
        return t.detach().cpu().numpy()
    return np.asarray(t)


def detections(output, threshold, segment):
    if hasattr(output, "xyxy"):
        boxes, scores, labels, masks = (
            output.xyxy,
            output.confidence,
            output.class_id,
            output.mask,
        )
    else:
        boxes, scores, labels, masks = (
            output["boxes"],
            output["scores"],
            output["labels"],
            output.get("masks"),
        )
    result = []
    for i, (box, score, label) in enumerate(
        zip(array(boxes), array(scores), array(labels), strict=True)
    ):
        if score < threshold:
            continue
        item = {"xyxy": box.tolist(), "class_id": int(label), "score": float(score)}
        if segment:
            if masks is None:
                raise ValueError("model did not produce instance masks")
            item["mask"] = mask_rle(array(masks[i]).squeeze() > 0.5)
        result.append(item)
    return {"detections": result}


def dense(flow):
    a = np.ascontiguousarray(array(flow).transpose(1, 2, 0), dtype="<f4")
    if a.shape[-1] != 2 or not np.isfinite(a).all():
        raise ValueError("expected finite two-channel pixel flow")
    return {
        "flow": {
            "shape": list(a.shape),
            "encoding": "zlib-base64-f32le",
            "direction": "first_to_second_dx_dy_pixels",
            "data": base64.b64encode(zlib.compress(a.tobytes(), 1)).decode(),
        }
    }


class NativeModel(VisionModel):
    def __init__(self, c):
        import torch

        self.c = c
        self.s = s = c.native
        if c.device == "cpu":
            torch.set_num_threads(threads(c))
        elif not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        module = import_module(s.module)
        factory = getattr(module, s.factory)
        if s.protocol == "predict":
            self.net = factory(c.weights, device=c.device)
        elif s.protocol == "prompt":
            model = factory[s.variant](checkpoint=c.weights).eval().to(c.device)
            self.net = getattr(module, s.predictor)(model)
        else:
            from torchvision.models import get_model_weights

            self.transform = get_model_weights(factory).DEFAULT.transforms()
            kwargs = {"weights": None}
            if "weights_backbone" in inspect.signature(factory).parameters:
                kwargs["weights_backbone"] = None
            self.net = factory(**kwargs)
            self.net.load_state_dict(
                torch.load(c.weights, map_location="cpu", weights_only=True)
            )
            self.net.to(c.device).eval()

        from .aituning import attach

        attach(self, c)

    def preprocess(self, tile):
        return tile.pixels

    def postprocess(self, outputs, tile):
        return outputs

    def warm(self):
        h, w = self.c.size
        x = np.zeros((3, h, w), np.uint8)
        prompt = (
            Prompt(points=[(w // 2, h // 2)], labels=[1])
            if self.s.protocol == "prompt"
            else None
        )
        self.infer([(x, prompt, x if self.s.task == "dense" else None)])

    def infer(self, batch):
        import torch

        with torch.inference_mode():
            # Video hands us stacked frames. Still requests carry optional metadata.
            records = [r if isinstance(r, tuple) else (r, None, None) for r in batch]
            if self.s.protocol == "vision":
                return self.vision(records)
            images = [
                np.ascontiguousarray(array(x).transpose(1, 2, 0)) for x, _, _ in records
            ]
            if self.s.protocol == "prompt":
                answers = []
                for image, (_, p, _) in zip(images, records, strict=True):
                    self.net.set_image(image)
                    try:
                        masks, scores, _ = self.net.predict(
                            point_coords=np.array(p.points, np.float32)
                            if p.points
                            else None,
                            point_labels=np.array(p.labels, np.int32)
                            if p.labels
                            else None,
                            box=np.array(p.box, np.float32) if p.box else None,
                            multimask_output=False,
                        )
                        answers.append(
                            {
                                "masks": [
                                    {"mask": mask_rle(m), "score": float(score)}
                                    for m, score in zip(masks, scores, strict=True)
                                ]
                            }
                        )
                    finally:
                        if hasattr(self.net, "reset_image"):
                            self.net.reset_image()
                return answers
            out = self.net.predict(
                images if len(images) > 1 else images[0], threshold=self.s.threshold
            )
            if not isinstance(out, (tuple, list)):
                out = [out]
            if len(out) != len(images):
                raise ValueError("predict batch length mismatch")
            return [
                detections(item, self.s.threshold, self.s.task == "segmentation")
                for item in out
            ]

    def vision(self, records):
        import torch
        import torch.nn.functional as F

        s = self.s

        def tensor(i):
            return torch.stack([torch.as_tensor(r[i]) for r in records]).to(
                self.c.device
            )

        if s.task == "dense":
            a, b = self.transform(tensor(0), tensor(2))
            result = self.net(a, b)
            return [
                dense(x) for x in (result[-1] if isinstance(result, list) else result)
            ]
        x = self.transform(tensor(0))
        y = self.net(x)
        if isinstance(y, dict) and "out" in y:
            if s.task != "segmentation":
                raise ValueError("semantic output requires segmentation")
            labels = F.interpolate(
                y["out"], size=self.c.size, mode="bilinear", align_corners=False
            ).argmax(1)
            return [
                {
                    "masks": [
                        {"class_id": int(k), "mask": mask_rle(m == k)}
                        for k in np.unique(m)
                    ]
                }
                for m in array(labels)
            ]
        return [detections(item, s.threshold, s.task == "segmentation") for item in y]
