#!/usr/bin/env python
"""Cut 224x224 H&E tiles and per-tile cell tables from WSI + single-cell AnnData.

For each sample the WSI is tiled on a non-overlapping grid anchored at (0, 0)
with stride = tile size. A tile is kept if it lies fully inside the slide and
contains at least ``--min_cells`` cell centroids (``adata.obsm['spatial']``,
level-0 WSI pixels). Every cell therefore belongs to at most one tile.

Output (under ``--out_dir``):
    tiles/<id>/<id>_<x>_<y>.png   RGB tile read at level 0
    tiles/<id>/<id>_<x>_<y>.npz   coords (tile-local px), X (log1p expression), genes
    index/<id>.csv                one row per tile
    all_patches.csv               merged index with paths relative to --out_dir

This reproduces the preprocessing used for the paper (10X-Xenium-52: 381,775
train / 23,412 val tiles, 2,998,191 test cells).

Example:
    python scripts/make_patches.py --wsi_dir /data/hest/wsis \
        --h5ad_dir /data/xenium52/st --out_dir /data/xenium52 --workers 8
"""

import argparse
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cello.tiling import tile_cells  # noqa: E402

INDEX_COLUMNS = ["patient", "x_corner", "y_corner", "x_center", "y_center",
                 "img_path", "npz_path", "n_cells"]


def _save_png(img, path):
    tmp = path + ".tmp"
    img.save(tmp, format="PNG")
    os.replace(tmp, path)


def _save_npz(path, **arrays):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def process_sample(pid, wsi_path, h5ad_path, out_dir, tile=224, stride=224, min_cells=1,
                   overwrite=False, local_cache=None):
    import anndata as ad
    import openslide

    t0 = time.time()
    cached = None
    if local_cache:
        # Random tile reads over network storage are slow; read from a local copy.
        os.makedirs(local_cache, exist_ok=True)
        cached = tempfile.mkdtemp(dir=local_cache)
        wsi_path = shutil.copy(wsi_path, cached)
    slide = openslide.OpenSlide(wsi_path)
    width, height = slide.dimensions

    adata = ad.read_h5ad(h5ad_path)
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)[:, :2]
    X = adata.X
    X = X.toarray().astype(np.float32) if hasattr(X, "toarray") else np.asarray(X, dtype=np.float32)
    genes = np.array([str(g) for g in adata.var_names])

    groups = tile_cells(coords, width, height, tile, stride, min_cells)
    tdir = os.path.join(out_dir, "tiles", pid)
    os.makedirs(tdir, exist_ok=True)

    rows = []
    for (x, y), r in groups.items():
        name = f"{pid}_{x}_{y}"
        png = os.path.join(tdir, name + ".png")
        npz = os.path.join(tdir, name + ".npz")
        if overwrite or not os.path.exists(png):
            _save_png(slide.read_region((x, y), 0, (tile, tile)).convert("RGB"), png)
        if overwrite or not os.path.exists(npz):
            rel = (coords[r] - np.array([x, y], dtype=np.float64)).astype(np.float32)
            _save_npz(npz, coords=rel, X=X[r], genes=genes)
        rows.append({"patient": pid, "x_corner": x, "y_corner": y,
                     "x_center": x + tile // 2, "y_center": y + tile // 2,
                     "img_path": os.path.relpath(png, out_dir),
                     "npz_path": os.path.relpath(npz, out_dir),
                     "n_cells": int(len(r))})
    slide.close()
    if cached:
        shutil.rmtree(cached, ignore_errors=True)

    df = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    os.makedirs(os.path.join(out_dir, "index"), exist_ok=True)
    df.to_csv(os.path.join(out_dir, "index", f"{pid}.csv"), index=False)
    return pid, len(df), int(df["n_cells"].sum()) if len(df) else 0, time.time() - t0


def find_wsi(wsi_dir, pid):
    for ext in (".tif", ".tiff", ".svs", ".ndpi"):
        p = os.path.join(wsi_dir, pid + ext)
        if os.path.exists(p):
            return p
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wsi_dir", required=True, help="directory with <id>.tif WSIs (HEST-1k 'wsis/')")
    ap.add_argument("--h5ad_dir", required=True, help="directory with <id>.h5ad single-cell AnnData")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split_csv", default=os.path.join(os.path.dirname(__file__), "..", "data",
                                                        "splits", "train_val_test_split.csv"),
                    help="samples to process (column 'id')")
    ap.add_argument("--patients", nargs="*", default=None, help="subset of sample ids")
    ap.add_argument("--tile", type=int, default=224)
    ap.add_argument("--stride", type=int, default=224)
    ap.add_argument("--min_cells", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--local_cache", default=None,
                    help="copy each WSI to this local directory before tiling (faster on network storage)")
    args = ap.parse_args()

    pids = args.patients or pd.read_csv(args.split_csv)["id"].astype(str).tolist()
    jobs = []
    for pid in pids:
        wsi = find_wsi(args.wsi_dir, pid)
        h5 = os.path.join(args.h5ad_dir, f"{pid}.h5ad")
        if wsi is None or not os.path.exists(h5):
            print(f"[skip] {pid}: WSI or h5ad not found", file=sys.stderr)
            continue
        jobs.append((pid, wsi, h5))

    os.makedirs(args.out_dir, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(process_sample, pid, wsi, h5, args.out_dir, args.tile, args.stride,
                            args.min_cells, args.overwrite, args.local_cache): pid
                for pid, wsi, h5 in jobs}
        for f in as_completed(futs):
            pid, n_tiles, n_cells, dt = f.result()
            print(f"{pid}: {n_tiles} tiles, {n_cells} cells ({dt / 60:.1f} min)", flush=True)

    parts = [pd.read_csv(os.path.join(args.out_dir, "index", f"{p}.csv"))
             for p in pids if os.path.exists(os.path.join(args.out_dir, "index", f"{p}.csv"))]
    merged = pd.concat(parts, ignore_index=True)
    merged.to_csv(os.path.join(args.out_dir, "all_patches.csv"), index=False)
    print(f"Wrote {len(merged)} tiles for {merged['patient'].nunique()} samples to "
          f"{os.path.join(args.out_dir, 'all_patches.csv')}")


if __name__ == "__main__":
    main()
