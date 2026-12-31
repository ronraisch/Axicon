"""Find lime paint in our synthetic overhead footage. No weights required."""

import cv2
import numpy as np

from axicon import VisionModel


class Lime(VisionModel):
    def preprocess(self, frame):
        return cv2.inRange(frame.rgb(), (120, 180, 0), (255, 255, 140))

    def predict_batch(self, x):
        # Keep batches rectangular even when the count varies per frame.
        return {"mask": x}

    def postprocess(self, outputs, frame):
        contours, _ = cv2.findContours(
            outputs["mask"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        boxes = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w >= 16 and h >= 24:
                boxes.append([x, y, x + w, y + h])
        return {"boxes": sorted(boxes)}
