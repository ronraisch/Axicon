from axicon import VisionModel


class Brightness(VisionModel):
    def predict_batch(self, x):
        return {"mean": x.mean(axis=(1, 2, 3))}
