from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

Path("data/v1").mkdir(exist_ok=True, parents=True)
with rasterio.open(
    "data/v1/demo.tif",
    "w",
    driver="GTiff",
    width=16,
    height=16,
    count=1,
    dtype="uint16",
    transform=from_origin(0, 16, 1, 1),
) as ds:
    ds.write(np.arange(256, dtype="uint16").reshape(1, 16, 16))
