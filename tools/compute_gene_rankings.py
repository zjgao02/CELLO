#!/usr/bin/env python
"""Precompute the HVG / SVG gene rankings used by evaluate.py.

For each slide: HVG = Seurat v3 rank on raw counts; SVG = Moran's I (squidpy)
on log-normalised counts. Both are computed from the single-cell AnnData the
tiles were cut from (``anndata_cell_centroids``), as in the paper.

Example:
    python tools/compute_gene_rankings.py --h5ad_dir /data/xenium52/st --out_dir data/gene_rankings
"""

import argparse
import json
import os
import sys

import anndata as ad
import pandas as pd

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO)
from cello.metrics import compute_hvg_ranking, compute_svg_ranking  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h5ad_dir", required=True)
    ap.add_argument("--out_dir", default=os.path.join(REPO, "data", "gene_rankings"))
    ap.add_argument("--split_csv", default=os.path.join(REPO, "data", "splits", "train_val_test_split.csv"))
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--n_jobs", type=int, default=8)
    args = ap.parse_args()

    df = pd.read_csv(args.split_csv)
    ids = df[df["split"].isin(args.splits)]["id"].astype(str).tolist()
    os.makedirs(args.out_dir, exist_ok=True)
    for pid in ids:
        adata = ad.read_h5ad(os.path.join(args.h5ad_dir, f"{pid}.h5ad"))
        r = {"hvg": compute_hvg_ranking(adata),
             "svg": compute_svg_ranking(adata, n_jobs=args.n_jobs)}
        with open(os.path.join(args.out_dir, f"{pid}.json"), "w") as f:
            json.dump(r, f)
        print(f"{pid}: {adata.n_obs} cells, {len(r['hvg'])} HVG-ranked, {len(r['svg'])} SVG-ranked genes",
              flush=True)


if __name__ == "__main__":
    main()
