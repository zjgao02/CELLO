"""Assignment of cells to the non-overlapping tile grid used throughout CELLO."""

import numpy as np
import pandas as pd


def tile_cells(coords, width, height, tile=224, stride=224, min_cells=1):
    """Group cells by grid tile.

    The grid is anchored at (0, 0) with the given stride; a tile is kept if it
    lies fully inside the ``width`` x ``height`` slide and holds at least
    ``min_cells`` centroids. Returns {(x0, y0): sorted row indices}.
    """
    coords = np.asarray(coords, dtype=np.float64)
    tx = np.floor(coords[:, 0] / stride).astype(np.int64)
    ty = np.floor(coords[:, 1] / stride).astype(np.int64)
    x0, y0 = tx * stride, ty * stride
    ok = (x0 >= 0) & (y0 >= 0) & (x0 + tile <= width) & (y0 + tile <= height)
    rows = np.nonzero(ok)[0]
    df = pd.DataFrame({"x0": x0[rows], "y0": y0[rows], "row": rows})
    groups = {}
    for (x, y), r in df.groupby(["x0", "y0"], sort=True)["row"]:
        r = np.sort(r.values)
        if len(r) >= min_cells:
            groups[(int(x), int(y))] = r
    return groups
