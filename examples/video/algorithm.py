"""Real image workload: Scharr edges, threshold and connected components."""

import cv2
import numpy as np

from axicon import StatefulVideoModel


class Edges(StatefulVideoModel):
    def preprocess(self, frame):
        return cv2.cvtColor(frame.rgb(), cv2.COLOR_RGB2GRAY)

    def predict_batch(self, x):
        def measure(grey):
            dx = cv2.Scharr(grey, cv2.CV_32F, 1, 0)
            dy = cv2.Scharr(grey, cv2.CV_32F, 0, 1)
            mask = (dx * dx + dy * dy > 250000).astype(np.uint8)
            return cv2.connectedComponents(mask)[0] - 1

        return {"regions": np.array([measure(frame) for frame in x])}

    def consume(self, outputs, frame, state):
        state["seen"] = state.get("seen", 0) + 1
        return {"regions": int(outputs["regions"]), "seen": state["seen"]}
