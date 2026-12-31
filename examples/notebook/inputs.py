"""Research helper. Stays out of the deployed service."""

from PIL import Image
import numpy as np


def read_example(path):
    return np.array(Image.open(path).convert("RGB").resize((384, 256)))
