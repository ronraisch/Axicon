"""Run against a trusted upstream checkout with net.pth. No upstream assets bundled."""

import json, shutil, subprocess, sys
from pathlib import Path
import yaml
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
from axicon import Config
from axicon.optimize import optimize
from axicon.package import package
from axicon.research import digest
from axicon.service import create_app


def serve():
    sys.path.insert(0, str(Path.cwd()))
    c = Config.model_validate(yaml.safe_load(Path("axicon.yaml").read_text()))
    with TestClient(create_app(c)) as client:
        res = client.post(
            "/v1/predict",
            json=dict(
                model_version="1",
                request_id="full",
                revision="v1",
                source="local",
                image_id="butterfly.png",
                window=dict(x=0, y=0, width=255, height=255),
            ),
        )
        res.raise_for_status()
        np.save("actual.npy", np.asarray(res.json()["rgb"], np.uint8))


def run():
    sys.path.insert(0, str(Path.cwd()))
    src = Path(__file__).resolve()
    shutil.copyfile(src.with_name("adapter.py"), "adapter.py")
    directory = Path("samples")
    directory.mkdir()
    for image in ("butterfly_GT", "zebra"):
        f = directory / (image + ".bmp")
        with Image.open(Path("data") / f.name) as original:
            original.crop((0, 0, 256, 256)).save(f)
        subprocess.run(
            [
                sys.executable,
                "test.py",
                "--weights-file",
                "net.pth",
                "--image-file",
                str(f),
                "--scale",
                "3",
            ],
            check=True,
        )

    def pair(name):
        return [
            np.array(Image.open(directory / f"{name}_{suffix}_x3.bmp").convert("RGB"))[
                :255, :255
            ]
            for suffix in ["bicubic", "srcnn"]
        ]

    for name, file in [("zebra", "tune"), ("butterfly_GT", "holdout")]:
        x, y = pair(name)
        np.savez(file + ".npz", pixels=x.transpose(2, 0, 1)[None], labels=y[None])
    c = Config(
        name="srcnn",
        version="1",
        engine="torch",
        size=(255, 255),
        sources={"local": "inputs"},
        entrypoint="adapter:Model",
        weights="net.pth",
        bands=[1, 2, 3],
        dtype="uint8",
        p95_ms=2000,
        max_drop=0.0001,
    )
    winner = optimize(c, "tune.npz", "holdout.npz", "release")
    package(winner, "image", ["models.py", "utils.py"])
    root = Path("image/inputs/v1")
    root.mkdir(parents=True)
    Image.fromarray(x).save(root / "butterfly.png")
    subprocess.run([sys.executable, str(src), "serve"], cwd="image", check=True)
    result = np.load("image/actual.npy")
    delta = np.abs(result.astype(float) - y)
    report = dict(
        engine=winner.engine,
        input_shape=x.shape,
        weights_sha256=digest("net.pth"),
        model_sha256=digest("models.py"),
        max_delta=float(delta.max()),
        matching_channels=float(np.mean(delta == 0)),
        matching_pixels=float(np.mean((delta == 0).all(-1))),
        holdout=json.loads(Path("release/holdout.json").read_text()),
    )
    Path("results.json").write_text(json.dumps(report, indent=2))
    assert delta.max() <= 1 and report["matching_channels"] >= 0.9999


if __name__ == "__main__":
    serve() if sys.argv[1:] else run()
