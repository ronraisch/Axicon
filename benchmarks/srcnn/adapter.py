"""Run alongside reviewed models.py and utils.py from yjn870/SRCNN-pytorch."""

import numpy as np
import torch
from axicon import VisionModel
from models import SRCNN
from utils import convert_rgb_to_ycbcr, convert_ycbcr_to_rgb


class Network(SRCNN):
    def forward(self, x):
        return {"y": super().forward(x).clamp(0.0, 1.0)}


class Model(VisionModel):
    def load_model(self, weights):
        model = Network()
        model.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)
        )
        return model

    def preprocess(self, tile):
        rgb = np.moveaxis(tile.pixels, 0, -1).astype(np.float32)
        return np.ascontiguousarray(convert_rgb_to_ycbcr(rgb)[None, :, :, 0] / 255.0)

    def postprocess(self, outputs, tile):
        ycc = convert_rgb_to_ycbcr(np.moveaxis(tile.pixels, 0, -1).astype(np.float32))
        ycc[..., 0] = outputs["y"][0] * 255.0
        rgb = np.clip(convert_ycbcr_to_rgb(ycc), 0, 255).astype(np.uint8)
        return {"rgb": rgb.tolist()}

    def evaluate(self, predictions, labels):
        return {
            "pixel_agreement": float(
                np.mean(np.array([p["rgb"] for p in predictions]) == labels)
            )
        }
