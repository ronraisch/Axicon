"""Opt-in S3 test only writes to a loopback test server on the supplied port."""

import os, asyncio
import numpy as np
import pytest, rasterio
from PIL import Image
from axicon import Config, Request
from axicon.pixels import Pixels


def images(path):
    x = np.random.default_rng(4).integers(0, 256, (291, 375, 3), dtype="uint8")
    im = Image.fromarray(x)
    im.save(path / "low.jpg", quality=25, subsampling=2)
    im.save(path / "high.jpeg", quality=95, subsampling=0)
    im.save(path / "progressive.jpg", progressive=True)
    im.save(path / "plain.png", compress_level=0)
    im.save(path / "compressed.png", compress_level=9)
    im.save(path / "lossless.jp2", irreversible=False)
    im.save(
        path / "lossy.jp2", irreversible=True, quality_mode="rates", quality_layers=[8]
    )
    im.save(path / "image.webp", lossless=True)
    for mode in ("LZW", "DEFLATE", "JPEG", "NONE", "ZSTD", "COG"):
        with rasterio.open(
            path / (mode + ".tif"),
            "w",
            driver="COG" if mode == "COG" else "GTiff",
            width=x.shape[1],
            height=x.shape[0],
            count=3,
            dtype="uint8",
            compress="DEFLATE" if mode == "COG" else mode,
            **(
                {}
                if mode == "COG"
                else {"tiled": True, "blockxsize": 128, "blockysize": 128}
            ),
        ) as ds:
            ds.write(x.transpose(2, 0, 1))


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("raster")
    path = root / "r1"
    path.mkdir()
    images(path)
    if port := os.getenv("AXICON_LOCAL_S3_PORT"):
        import boto3
        from botocore.config import Config as AWS

        assert port.isdigit()
        client = boto3.client(
            "s3",
            endpoint_url="http://127.0.0.1:" + port,
            config=AWS(proxies={}),
            aws_access_key_id="S3RVER",
            aws_secret_access_key="S3RVER",
            region_name="us-east-1",
        )
        import uuid

        bucket = "fixture-" + uuid.uuid4().hex[:12]
        client.create_bucket(Bucket=bucket)
        for p in path.iterdir():
            client.put_object(Bucket=bucket, Key="r1/" + p.name, Body=p.read_bytes())
        yield path, "s3://" + bucket
        for p in path.iterdir():
            client.delete_object(Bucket=bucket, Key="r1/" + p.name)
        client.delete_bucket(Bucket=bucket)
    else:
        yield path, str(root)


@pytest.mark.parametrize(
    "name",
    "low.jpg high.jpeg progressive.jpg plain.png compressed.png lossless.jp2 lossy.jp2 image.webp LZW.tif DEFLATE.tif JPEG.tif NONE.tif ZSTD.tif COG.tif".split(),
)
def test_windows(files, name):
    path, root = files
    with rasterio.open(path / name) as ds:
        ref = ds.read([3, 1, 2])

    async def run():
        cfg = Config(
            name="stream",
            version="1",
            entrypoint="unused:M",
            sources={"disk": root},
            size=(48, 64),
            bands=[3, 1, 2],
            dtype="uint8",
            raster_workers=1,
        )
        for cache in (0, 16):
            cfg.decode_cache_mb = cache
            reader = Pixels(cfg)
            try:
                for x, y in [(131, 91), (0, 0), (350, 280), (12, 101)]:
                    req = Request(
                        request_id="q",
                        model_version="1",
                        source="disk",
                        revision="r1",
                        image_id=name,
                        window=dict(x=x, y=y, width=64, height=48),
                    )
                    tile = await reader.read(req)
                    crop = ref[:, y : y + 48, x : x + 64]
                    _, h, w = crop.shape
                    np.testing.assert_array_equal(tile.pixels[:, :h, :w], crop)
                    assert (
                        tile.valid.sum() == h * w
                        and not tile.pixels[:, ~tile.valid].any()
                    )
                    tile.pixels[:] = 0
            finally:
                await reader.close()

    asyncio.run(run())


@pytest.mark.parametrize("max_pixels", [None, 200])
def test_live_crop(tmp_path, max_pixels):
    import socket, threading, time
    import uvicorn
    from axicon.crops import crop_app

    path = tmp_path / "r1"
    path.mkdir()
    images(path)
    c = Config(
        name="stream",
        version="1",
        entrypoint="unused:M",
        sources={"disk": str(tmp_path)},
        size=(48, 64),
        bands=[3, 1, 2],
        dtype="uint8",
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(crop_app(c, "disk", max_pixels), log_level="error")
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [listener]}, daemon=True
        )
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.03)
            assert server.started

            async def compare():
                client = Pixels(
                    c.model_copy(
                        update={"sources": {"http": f"http://127.0.0.1:{port}/window"}}
                    )
                )
                try:
                    for p in (
                        [path / "compressed.png"] if max_pixels else path.iterdir()
                    ):
                        with rasterio.open(p) as ds:
                            ref = ds.read([3, 1, 2])
                        for x, y in [(3, 4), (370, 275)]:
                            req = Request(
                                request_id="api",
                                model_version="1",
                                source="http",
                                revision="r1",
                                image_id=p.name,
                                window=dict(x=x, y=y, width=64, height=48),
                            )
                            tile = await client.read(req)
                            crop = ref[:, y : y + 48, x : x + 64]
                            _, h, w = crop.shape
                            np.testing.assert_array_equal(tile.pixels[:, :h, :w], crop)
                            assert tile.valid.sum() == h * w
                finally:
                    await client.close()

            asyncio.run(compare())
        finally:
            server.should_exit = True
            thread.join(4)


@pytest.mark.parametrize("ext", ["png", "jp2", "tif"])
def test_uint16(tmp_path, ext):
    (tmp_path / "r1").mkdir()
    src = np.random.default_rng(15).integers(0, 65536, (151, 173), dtype=np.uint16)
    name = "test." + ext
    Image.fromarray(src).save(tmp_path / "r1" / name)

    async def run():
        c = Config(
            name="depth",
            entrypoint="a:b",
            version="1",
            sources={"disk": str(tmp_path)},
            size=[32, 32],
        )
        reader = Pixels(c)
        try:
            r = Request(
                request_id="q",
                model_version="1",
                source="disk",
                revision="r1",
                image_id=name,
                window=dict(x=9, y=99, width=32, height=32),
            )
            np.testing.assert_array_equal(
                (await reader.read(r)).pixels[0], src[99:131, 9:41]
            )
        finally:
            await reader.close()

    asyncio.run(run())
