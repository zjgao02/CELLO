#!/usr/bin/env python
"""Evaluate a CELLO checkpoint on the test (or val) slides.

Every cell of every tile is predicted and compared with its measured
expression. Per slide we report the gene-wise PCC averaged over all measured
genes and over the MPG / HVG / SVG top-k subsets (see cello/metrics.py), then
the mean over in-distribution (ID) and out-of-distribution (OOD) slides.

Example:
    python scripts/evaluate.py --checkpoint checkpoints/cello_virchow2/best_model.pt \
        --data_root data/xenium52 --split test --out_csv results/cello_test.csv
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cello.dataset import PatchDataset, load_patch_index  # noqa: E402
from cello.engine import predict_slide, slide_indices  # noqa: E402
from cello.metrics import (add_subset_metrics, compute_all_metrics,  # noqa: E402
                           compute_hvg_ranking, compute_svg_ranking)
from cello.model import load_checkpoint  # noqa: E402

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def load_rankings(pid, rankings_dir, h5ad_dir, exclude_control_probes, skip_svg):
    if rankings_dir:
        p = os.path.join(rankings_dir, f"{pid}.json")
        if os.path.exists(p):
            with open(p) as f:
                r = json.load(f)
            if exclude_control_probes:
                from cello.metrics import is_control_probe
                r = {k: [g for g in v if not is_control_probe(g)] for k, v in r.items()}
            return r
    if h5ad_dir:
        import anndata as ad
        adata = ad.read_h5ad(os.path.join(h5ad_dir, f"{pid}.h5ad"))
        r = {"hvg": compute_hvg_ranking(adata, exclude_control_probes)}
        if not skip_svg:
            r["svg"] = compute_svg_ranking(adata, exclude_control_probes=exclude_control_probes)
        return r
    return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_root", default=os.path.join(REPO, "data", "xenium52"),
                    help="directory written by download_data.py (or make_patches.py)")
    ap.add_argument("--patch_index_csv", default=None, help="default: <data_root>/all_patches.csv")
    ap.add_argument("--split_csv", default=os.path.join(REPO, "data", "splits", "train_val_test_split.csv"))
    ap.add_argument("--samples_csv", default=os.path.join(REPO, "data", "samples.csv"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--patients", nargs="*", default=None, help="evaluate only these slides")
    ap.add_argument("--rankings_dir", default=os.path.join(REPO, "data", "gene_rankings"),
                    help="precomputed HVG/SVG rankings (<id>.json)")
    ap.add_argument("--h5ad_dir", default=None, help="compute HVG/SVG rankings from <id>.h5ad instead")
    ap.add_argument("--k", default="10,50,200")
    ap.add_argument("--hvg_pool", type=int, default=200)
    ap.add_argument("--svg_pool", type=int, default=200)
    ap.add_argument("--skip_svg", action="store_true")
    ap.add_argument("--exclude_control_probes", action="store_true",
                    help="drop Xenium negative-control / antisense probes from all metrics "
                         "(not done in the paper)")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_csv", default=None)
    args = ap.parse_args()

    k_values = [int(k) for k in args.k.split(",")]
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, config, union_genes = load_checkpoint(args.checkpoint, device)
    union_map = {g: i for i, g in enumerate(union_genes)}
    print(f"Loaded {args.checkpoint}: encoder={config.get('vision_encoder')}, "
          f"mode={config.get('cell_feature_mode', 'cross_attn')}, {len(union_genes)} genes")

    index_csv = args.patch_index_csv or os.path.join(args.data_root, "all_patches.csv")
    df = load_patch_index(index_csv, args.split_csv, None if args.patients else args.split,
                          data_root=args.data_root, patients=args.patients)
    ds = PatchDataset(df, union_genes, img_size=config.get("img_size", 224),
                      max_cells_per_patch=config.get("max_cells_per_patch", 256), augment=False)
    groups = slide_indices(ds)
    print(f"{len(ds)} tiles from {len(groups)} slides")

    results, gene_rows = [], []
    for pid, idx in groups.items():
        t0 = time.time()
        preds, gts = predict_slide(model, ds, idx, union_map, device, args.batch_size, args.num_workers)
        if preds is None:
            print(f"[{pid}] no predictions")
            continue
        res = compute_all_metrics(preds, gts, union_genes, args.exclude_control_probes)
        rankings = load_rankings(pid, args.rankings_dir, args.h5ad_dir,
                                 args.exclude_control_probes, args.skip_svg)
        add_subset_metrics(res, rankings, k_values, args.hvg_pool, args.svg_pool)
        res["patient_id"] = pid
        res["time_sec"] = time.time() - t0
        for g, v in res["gene_pcc_dict"].items():
            gene_rows.append({"patient_id": pid, "gene": g, "pcc": v})
        results.append(res)
        msg = " | ".join(f"{fam.upper()}-{k} {res.get(f'{fam}_pcc_{k}', np.nan):.4f}"
                         for fam in ("mp", "hvg", "svg") for k in k_values)
        print(f"[{pid}] cells={res['n_cells']} genes={res['valid_genes']} "
              f"gene_pcc={res['gene_pcc']:.4f} | {msg}", flush=True)
        del preds, gts

    cols = ["patient_id", "n_cells", "valid_genes", "gene_pcc", "cell_pcc", "flatten_pcc"]
    cols += [f"{fam}_pcc_{k}" for fam in ("mp", "hvg", "svg") for k in k_values]
    table = pd.DataFrame([{c: r.get(c, np.nan) for c in cols} for r in results])

    if os.path.exists(args.samples_csv) and len(table):
        meta = pd.read_csv(args.samples_csv).set_index("id")
        table["organ"] = table["patient_id"].map(meta["organ"])
        if "setting" in meta.columns:
            table["setting"] = table["patient_id"].map(meta["setting"])
            num = [c for c in cols if c not in ("patient_id",)]
            summary = table.groupby("setting")[num].mean().reset_index().rename(
                columns={"setting": "patient_id"})
            summary["patient_id"] = "MEAN_" + summary["patient_id"].astype(str)
            table = pd.concat([table, summary], ignore_index=True)
            print(summary[["patient_id"] + [c for c in cols if c.startswith(("mp_", "hvg_", "svg_"))]]
                  .to_string(index=False, float_format="%.4f"))

    out_csv = args.out_csv or os.path.join(os.path.dirname(args.checkpoint), f"eval_{args.split}.csv")
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    table.to_csv(out_csv, index=False)
    pd.DataFrame(gene_rows).to_csv(out_csv.replace(".csv", "_per_gene.csv"), index=False)
    print(f"Saved {out_csv}")


if __name__ == "__main__":
    main()
