"""Metrics on labeled inputs. Boxes in pixels, event times in seconds."""

import numpy as np


def classification(scores, labels):
    import torch
    from torchmetrics.functional.classification import (
        multiclass_accuracy,
        multiclass_auroc,
        multiclass_f1_score,
    )

    p = torch.as_tensor(scores, dtype=torch.float32).softmax(-1)
    y = torch.as_tensor(labels, dtype=torch.long)
    c = p.shape[1]
    if (
        y.shape != (len(p),)
        or not len(p)
        or torch.any(y < 0)
        or torch.any(y >= c)
        or not torch.isfinite(p).all()
    ):
        raise ValueError("invalid classification scores or label IDs")
    result = {
        "accuracy": float(multiclass_accuracy(p, y, c, average="micro")),
        "macro_f1": float(multiclass_f1_score(p, y, c)),
    }
    if len(y.unique()) == c:
        result["macro_auroc"] = float(multiclass_auroc(p, y, c))
    return result


def detection(pred, truth):
    import torch
    from torchmetrics.detection.mean_ap import MeanAveragePrecision

    metric = MeanAveragePrecision(class_metrics=True)

    def tensors(items):
        return [
            {
                k: torch.tensor(
                    r[k], dtype=torch.long if k == "labels" else torch.float32
                ).reshape((-1, 4) if k == "boxes" else (-1,))
                for k in ("boxes", "labels", "scores")
                if k in r
            }
            for r in items
        ]

    metric.update(tensors(pred), tensors(truth))
    return {k: v.tolist() for k, v in metric.compute().items()}


def segmentation(pred, truth):
    import torch
    from torchmetrics.functional.classification import (
        binary_f1_score,
        binary_jaccard_index,
    )

    x, y = torch.as_tensor(pred), torch.as_tensor(truth)
    return {
        "iou": float(binary_jaccard_index(x, y)),
        "dice": float(binary_f1_score(x, y)),
    }


def retrieval(similarities, relevant, k=10):
    import torch
    from torchmetrics.retrieval import RetrievalMAP, RetrievalRecall

    s = torch.tensor(similarities, dtype=torch.float32)
    t = torch.tensor(relevant, dtype=torch.bool)
    idx = torch.arange(s.shape[0])[:, None].expand_as(s)
    return {
        "recall_at_k": float(RetrievalRecall(top_k=k)(s, t, idx)),
        "mAP": float(RetrievalMAP()(s, t, idx)),
    }


def tracking(data):
    from trackeval.metrics import CLEAR, HOTA, Identity

    data = dict(data)
    for key in ["gt_ids", "tracker_ids", "similarity_scores"]:
        data[key] = [
            np.asarray(x, dtype=float if key == "similarity_scores" else int)
            for x in data[key]
        ]
    out = {}
    for metric in [HOTA(), Identity(), CLEAR()]:
        for k, v in metric.eval_sequence(data).items():
            if k in ("HOTA", "IDF1", "MOTA", "IDSW"):
                out[k] = float(np.mean(v))
    return out


def events(pred, truth, hours, threshold=0.5):
    """One class, disjoint event IDs. Match by temporal IoU."""
    from scipy.optimize import linear_sum_assignment

    a, b = [np.asarray(x, float).reshape(-1, 2) for x in [pred, truth]]
    if (
        hours <= 0
        or not 0 < threshold <= 1
        or any(np.any(x[:, 1] <= x[:, 0]) for x in (a, b))
    ):
        raise ValueError("invalid intervals")
    inter = np.maximum(
        0, np.minimum(a[:, 1, None], b[:, 1]) - np.maximum(a[:, 0, None], b[:, 0])
    )
    iou = inter / ((a[:, 1] - a[:, 0])[:, None] + (b[:, 1] - b[:, 0]) - inter)
    ok = iou >= threshold
    i, j = linear_sum_assignment(ok * (len(a) + 1) + iou, maximize=True)
    keep = ok[i, j]
    hits = int(sum(keep))
    return {
        "recall": hits / len(b) if len(b) else None,
        "false_alarms_hour": (len(a) - hits) / hours,
        "delay": float(np.maximum(0, a[i[keep], 0] - b[j[keep], 0]).mean())
        if hits
        else None,
    }


def oriented(pred, truth, threshold=0.5):
    """One class per call. Input polygons in pixel coordinates. All-points AP."""
    from shapely import Polygon

    gt = [(r["image"], Polygon(r["polygon"])) for r in truth]
    if not gt or not 0 < threshold <= 1:
        raise ValueError("need labels and valid IoU")
    hits = set()
    tp = []
    for r in sorted(pred, key=lambda r: -r["score"]):
        p = Polygon(r["polygon"])
        score, i = max(
            (
                (p.intersection(q).area / p.union(q).area, i)
                for i, (image, q) in enumerate(gt)
                if i not in hits and image == r["image"]
            ),
            default=(0, None),
        )
        if score >= threshold:
            hits.add(i)
        tp.append(int(score >= threshold))
    precision = np.cumsum(tp) / np.arange(1, len(tp) + 1)
    bins = {}
    for i, (_, p) in enumerate(gt):
        label = "tiny" if p.area < 100 else "small" if p.area < 1024 else "large"
        bins.setdefault(label, []).append(i in hits)
    return {
        "ap": float(
            np.sum(np.maximum.accumulate(precision[::-1])[::-1] * tp) / len(gt)
        ),
        "recall": len(hits) / len(gt),
        "recall_by_area": {k: float(np.mean(v)) for k, v in bins.items()},
    }


def slices(rows, keys, scorer):
    groups = {}
    for r in rows:
        if r.get("reviewed", True):
            groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    return [
        {"slice": dict(zip(keys, k)), "n": len(v), "metrics": scorer(v)}
        for k, v in groups.items()
    ]


def hard_examples(bundle, limit=50):
    from scipy.special import softmax

    probs = softmax(bundle["optimized"], axis=-1)
    ids = probs.argmax(1)
    risk = (
        (ids != bundle["labels"]) * 2
        + (ids != bundle["research"].argmax(1))
        + 1
        - probs.max(1)
    )
    seen = set()
    result = []
    for i in np.argsort(-risk):
        raw = bundle["pixels"][i].tobytes()
        if raw not in seen:
            result.append(int(i))
            seen.add(raw)
        if len(result) >= limit:
            break
    return result


def gallery(bundle, directory, limit=50):
    from pathlib import Path

    import fiftyone as fo
    from PIL import Image

    d = Path(directory).resolve()
    d.mkdir(mode=0o700)
    ds = fo.Dataset()
    with np.load(bundle, allow_pickle=False) as b:
        for i in hard_examples(b, limit):
            path = d / f"{i}.png"
            Image.fromarray(np.moveaxis(b["pixels"][i], 0, -1).squeeze()).save(path)
            sample = fo.Sample(filepath=str(path))
            for k in ["research", "service", "optimized"]:
                sample[k] = fo.Classification(label=str(b[k][i].argmax()))
            sample["truth"] = fo.Classification(label=str(b["labels"][i]))
            ds.add_sample(sample)
    fo.launch_app(ds, address="127.0.0.1").wait()
