#!/usr/bin/env python
"""Download the 52 10X-Xenium-52 whole-slide images from HEST-1k.

The WSIs are only needed to re-run the preprocessing (make_patches.py) or to
run whole-slide inference; the preprocessed tiles are hosted separately.
HEST-1k is gated: accept its terms at https://huggingface.co/datasets/MahmoodLab/hest
and log in with ``huggingface-cli login`` first.

Example:
    python scripts/download_hest_wsis.py --out_dir /data/hest
    # -> /data/hest/wsis/<id>.tif
"""

import argparse
import os

import pandas as pd
from huggingface_hub import snapshot_download

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split_csv", default=os.path.join(REPO, "data", "splits", "train_val_test_split.csv"))
    ap.add_argument("--split", default=None, choices=["train", "val", "test"], help="only this split")
    ap.add_argument("--patients", nargs="*", default=None)
    ap.add_argument("--max_workers", type=int, default=8)
    args = ap.parse_args()

    df = pd.read_csv(args.split_csv)
    if args.split:
        df = df[df["split"] == args.split]
    ids = args.patients or df["id"].astype(str).tolist()
    snapshot_download("MahmoodLab/hest", repo_type="dataset", local_dir=args.out_dir,
                      allow_patterns=[f"wsis/{i}.tif" for i in ids], max_workers=args.max_workers)
    print(f"Downloaded {len(ids)} WSIs to {os.path.join(args.out_dir, 'wsis')}")


if __name__ == "__main__":
    main()
