"""Isolate association by replaying hand-labeled boxes on two real clips."""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from axicon.video_io import Frame
from axicon.video_state import tracker, tracks

# (center x, top y, bottom y) measured in the resized crops. None = out of view.
SCENES = {
    "vtest.avi": (
        "45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf",
        69,
        [
            (
                19,
                [
                    (71, 28, 67),
                    (68, 28, 67),
                    (66, 28, 67),
                    (57, 28, 67),
                    (45, 30, 71),
                    (43, 30, 71),
                    (44, 30, 73),
                    (45, 32, 74),
                    (63, 37, 80),
                    (65, 38, 80),
                    (66, 39, 82),
                    (69, 39, 82),
                    (89, 42, 88),
                    (92, 43, 89),
                    (101, 45, 91),
                    (105, 45, 92),
                    (141, 50, 94),
                    (149, 51, 95),
                    (155, 51, 96),
                    (158, 51, 97),
                    (186, 53, 99),
                    (190, 53, 99),
                    (202, 54, 103),
                    (207, 54, 103),
                    (247, 58, 108),
                ],
            ),
            (
                21,
                [
                    (271, 55, 115),
                    (269, 54, 112),
                    (267, 52, 112),
                    (265, 51, 110),
                    (259, 44, 103),
                    (257, 43, 98),
                    (255, 41, 98),
                    (255, 40, 97),
                    (253, 32, 84),
                    (255, 31, 83),
                    (255, 31, 82),
                    (257, 30, 81),
                    (262, 24, 73),
                    (264, 23, 72),
                    (268, 21, 70),
                    (269, 21, 69),
                    (281, 15, 61),
                    (285, 14, 60),
                    (286, 13, 59),
                    (288, 13, 58),
                    (296, 9, 53),
                    (299, 9, 53),
                    (304, 7, 51),
                    (307, 6, 50),
                    (319, 2, 42),
                ],
            ),
        ],
    ),
    "people.mp4": (
        "18ffe8672d741e3e29c9d891d22c59d453720b086c25b35c88b393d55f92f693",
        24,
        [
            (
                39,
                [
                    (128, 102, 210),
                    (130, 96, 210),
                    (134, 90, 210),
                    (136, 84, 210),
                    (153, 65, 188),
                    (154, 61, 183),
                    (160, 55, 162),
                    (163, 52, 157),
                    (189, 43, 140),
                    (196, 42, 138),
                    (199, 44, 135),
                    (202, 42, 132),
                    (224, 41, 128),
                    (229, 40, 128),
                    (240, 40, 124),
                    (246, 39, 124),
                    (270, 41, 119),
                    (273, 41, 117),
                    (276, 41, 117),
                    (280, 42, 117),
                    (298, 46, 117),
                    (300, 46, 117),
                    (307, 46, 115),
                    (310, 46, 115),
                    None,
                ],
            )
        ],
    ),
}


def evaluate(path, kind, clock, occlude):
    digest, start, labels = SCENES[path.name]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    source = cv2.VideoCapture(str(path))
    fps = source.get(cv2.CAP_PROP_FPS)
    engine = tracker(kind, fps)
    update = engine.update
    if clock == "fixed":
        engine.update = lambda d, timestamp, **kw: update(d, **kw)
    indices = np.cumsum([start] + [1, 1, 1, 5, 1, 2, 1, 7] * 3)
    pairs = []
    last = {}
    switches = gt = 0
    for index in range(indices[-1] + 1):
        ok, image = source.read()
        if index not in indices:
            continue
        assert ok
        j = int(np.searchsorted(indices, index))
        stamp = source.get(cv2.CAP_PROP_POS_MSEC) / 1000
        assert abs(stamp - index / fps) < 0.001
        crop = (
            cv2.resize(image, (520, 350))[75:215, 140:470]
            if start == 69
            else cv2.resize(image, (330, 210))
        )
        f = Frame(
            "clip",
            index,
            stamp,
            crop[:, :, ::-1].transpose(2, 0, 1),
            None,
            "seconds",
            fps,
        )
        rows = []
        ids = []
        for identity, (width, points) in enumerate(labels):
            if points[j] is None:
                continue
            gt += 1
            if occlude and j in (6, 7, 14, 15):
                continue
            x, y, z = points[j]
            rows.append(
                dict(xyxy=[x - width / 2, y, x + width / 2, z], score=0.99, class_id=1)
            )
            ids.append(identity)
        output = tracks(engine, f, rows)
        for prediction in output:
            tid = prediction["track_id"]
            if tid < 0:
                continue
            # Both upstream engines return the input box for each detection.
            match = [
                i
                for i, r in zip(ids, rows)
                if np.allclose(r["xyxy"], prediction["xyxy"])
            ]
            assert len(match) == 1
            identity = match[0]
            switches += int(identity in last and last[identity] != tid)
            last[identity] = tid
            pairs.append((identity, tid))
    source.release()
    matrix = np.zeros((len(labels), max(t for i, t in pairs) + 1), int)
    for a, b in pairs:
        matrix[a, b] += 1
    same = int(matrix[linear_sum_assignment(-matrix)].sum())
    return dict(
        gt=gt,
        assigned=len(pairs),
        idtp=same,
        idf1=round(200 * same / (gt + len(pairs)), 2),
        id_changes=switches,
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    print(
        json.dumps(
            [
                dict(
                    video=v,
                    tracker=k,
                    clock=c,
                    masked=mask,
                    **evaluate(Path(sys.argv[1]) / v, k, c, mask),
                )
                for v in SCENES
                for k in ["byte", "bot"]
                for mask in [False, True]
                for c in ["fixed", "pts"]
            ],
            indent=2,
        )
    )
