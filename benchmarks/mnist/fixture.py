"""Run inside pytorch/examples/mnist after reviewing and training main.py."""

import sys
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets, transforms

sys.path.insert(0, str(Path.cwd()))
from main import Net

torch.set_num_threads(2)
model = Net().eval()
model.load_state_dict(torch.load("mnist_cnn.pt", weights_only=True, map_location="cpu"))
data = datasets.MNIST(
    "../data",
    train=False,
    transform=transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    ),
)
for name, start, n in [("tune", 0, 128), ("holdout", 128, 512)]:
    x = torch.stack([data[j][0] for j in range(start, start + n)])
    with torch.inference_mode():
        y = torch.cat([model(batch) for batch in x.split(8)])
    np.savez(
        name + ".npz",
        pixels=data.data[start : start + n, None].numpy(),
        labels=data.targets[start : start + n].numpy(),
        normalized=x.numpy(),
        scores=y.numpy(),
    )
