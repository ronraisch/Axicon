"""Internal crop server for the Axicon HTTP connector."""

import asyncio
import os
from contextlib import asynccontextmanager
from secrets import compare_digest
from fastapi import FastAPI, HTTPException, Header, Response
import numpy as np
from . import Request, Strict, Window
from .pixels import Pixels, OutsideRaster
from . import Tile


class Crop(Strict):
    image_id: str
    revision: str
    window: Window
    bands: list[int]


def crop_app(c, source, max_pixels=None):
    if c.sources[source].startswith(("http:", "https:", "plugin:")):
        raise ValueError("choose a storage source")
    token = os.environ.get("AXICON_CROP_TOKEN")

    @asynccontextmanager
    async def lifespan(app):
        app.state.reader = Pixels(
            c.model_copy(update={"sources": {source: c.sources[source]}})
        )
        try:
            yield
        finally:
            await app.state.reader.close()

    app = FastAPI(lifespan=lifespan)
    slots = asyncio.Semaphore(c.capacity)

    @app.post("/window")
    async def window(body: Crop, authorization: str = Header("")):
        if token and not compare_digest(authorization, "Bearer " + token):
            raise HTTPException(401)
        if (
            body.bands != c.bands
            or body.window.height > c.size[0]
            or body.window.width > c.size[1]
        ):
            raise HTTPException(422)
        if (
            max_pixels is not None
            and body.window.width * body.window.height > max_pixels
        ):
            raise HTTPException(413)
        if slots.locked():
            raise HTTPException(429)
        async with slots:
            try:
                r = Request(
                    request_id="crop",
                    model_version=c.version,
                    source=source,
                    **body.model_dump(exclude={"bands"}),
                )
                t = await app.state.reader.read(r)
            except OutsideRaster:
                # A subwindow of a padded parent may lie entirely outside the image.
                shape = (body.window.height, body.window.width)
                t = Tile(
                    np.zeros((len(c.bands), *shape), c.dtype), np.zeros(shape, bool)
                )
            except ValueError:
                raise HTTPException(422) from None
            except OSError:
                raise HTTPException(503) from None
            data = t.pixels.astype(
                np.dtype(c.dtype).newbyteorder("<"), copy=False
            ).tobytes()
            headers = {"X-Revision": body.revision}
            if not t.valid.all():
                headers["X-Mask"] = "u8"
                data += t.valid.tobytes()
            return Response(
                data, headers=headers, media_type="application/octet-stream"
            )

    return app
