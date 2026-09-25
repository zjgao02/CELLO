#!/usr/bin/env python
"""Predict single-cell gene expression for a whole-slide image.

Input: an H&E WSI and cell centroids in level-0 pixel coordinates (from any
segmentation / detection tool). The slide is tiled on the same non-overlapping
224 px grid as the training data, each tile is read lazily, and every cell is
predicted from the tile that contains it. Cells in tiles that do not fit fully
inside the slide are skipped.

Output: an AnnData (.h5ad) with the predicted log1p expression over the model's
gene vocabulary (X), the input cell order in ``obs``, and ``obsm['spatial']``.

Examples:
    # centroids from an AnnData (obsm['spatial'])
    python scripts/predict_wsi.py --checkpoint best_model.pt --wsi slide.tif \
        --cells cells.h5ad --out pred.h5ad
    # centroids from a CSV with x / y columns
    python scripts/predict_wsi.py --checkpoint best_model.pt --wsi slide.tif \
        --cells centroids.csv --x_col x --y_col y --id_col cell_id --out pred.h5ad
"""

import argparse
import os
import sys
import time

import anndata as ad
import numpy as np
import openslide
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cello.dataset import to_tensor  # noqa: E402
from cello.model import load_checkpoint  # noqa: E402
from cello.tiling import tile_cells  # noqa: E402


def read_centroids(path, x_col, y_col, id_col=None):
    if path.endswith(".h5ad"):
        a = ad.read_h5ad(path, backed="r")
        xy = np.asarray(a.obsm["spatial"], dtype=np.float64)[:, :2]
        names = a.obs_names.astype(str).tolist()
        return xy, names
    df = pd.read_csv(path)
    names = df[id_col].astype(str).tolist() if id_col else [str(i) for i in range(len(df))]
    return df[[x_col, y_col]].to_numpy(np.float64), names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--wsi", required=True)
    ap.add_argument("--cells", required=True, help=".h5ad (obsm['spatial']) or .csv with centroid columns")
    ap.add_argument("--x_col", default="x")
    ap.add_argument("--y_col", default="y")
    ap.add_argument("--id_col", default=None, help="CSV column with cell ids (default: row number)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--genes", nargs="*", default=None, help="write only these genes")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, config, union_genes = load_checkpoint(args.checkpoint, device)
    tile = config.get("img_size", 224)
    keep = list(range(len(union_genes)))
    if args.genes:
        idx = {g: i for i, g in enumerate(union_genes)}
        missing = [g for g in args.genes if g not in idx]
        if missing:
            print(f"not in the model vocabulary, skipped: {missing}")
        keep = [idx[g] for g in args.genes if g in idx]
    keep_t = torch.tensor(keep)

    xy, names = read_centroids(args.cells, args.x_col, args.y_col, args.id_col)
    slide = openslide.OpenSlide(args.wsi)
    width, height = slide.dimensions
    groups = list(tile_cells(xy, width, height, tile=tile, stride=tile, min_cells=1).items())
    n_in = sum(len(r) for _, r in groups)
    print(f"{len(xy)} cells, {len(groups)} tiles; {len(xy) - n_in} cells outside full tiles are skipped")

    pred = np.full((len(xy), len(keep)), np.nan, dtype=np.float32)
    t0 = time.time()
    for s in range(0, len(groups), args.batch_size):
        chunk = groups[s:s + args.batch_size]
        imgs = torch.stack([to_tensor(slide.read_region((x, y), 0, (tile, tile)).convert("RGB"))
                            for (x, y), _ in chunk])
        cell_xy = [torch.from_numpy((xy[r] - np.array([x, y])).astype(np.float32)) for (x, y), r in chunk]
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            outs = model.predict(imgs, cell_xy)
        for ((_, _), r), o in zip(chunk, outs):
            pred[r] = o[:, keep_t].numpy()
        if (s // args.batch_size) % 50 == 0:
            print(f"  {min(s + args.batch_size, len(groups))}/{len(groups)} tiles "
                  f"({time.time() - t0:.0f}s)", flush=True)
    slide.close()

    done = ~np.isnan(pred[:, 0]) if len(keep) else np.zeros(len(xy), bool)
    out = ad.AnnData(X=pred[done],
                     obs=pd.DataFrame(index=np.asarray(names)[done]),
                     var=pd.DataFrame(index=[union_genes[i] for i in keep]))
    out.obsm["spatial"] = xy[done]
    out.uns["cello"] = {"checkpoint": os.path.abspath(args.checkpoint), "wsi": os.path.abspath(args.wsi),
                        "expression": "predicted log1p(normalize_total(counts, 100))"}
    out.write_h5ad(args.out)
    print(f"wrote {out.n_obs} cells x {out.n_vars} genes to {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
