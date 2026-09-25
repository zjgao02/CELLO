#!/usr/bin/env python
"""Download the preprocessed 10X-Xenium-52 data and unpack the tiles.

    python scripts/download_data.py                 # all 52 samples -> data/xenium52 (~40 GB)
    python scripts/download_data.py --split test    # only what evaluation needs
    python scripts/download_data.py --no_st         # skip the per-sample AnnData files
    python scripts/download_data.py --samples NCBI879 TENX148

Re-running skips samples that are already unpacked.
"""

import argparse
import os
import tarfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from huggingface_hub import snapshot_download

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HF_REPO = "gaozijun/cello_data"
META = ["README.md", "all_patches.csv", "samples.csv", "gene_vocab.csv",
        "splits/*", "gene_rankings/*"]


def is_unpacked(out_dir, pid, n_files):
    d = os.path.join(out_dir, "tiles", pid)
    return os.path.isdir(d) and len(os.listdir(d)) == n_files


def unpack(out_dir, pid):
    tar = os.path.join(out_dir, "tiles", f"{pid}.tar")
    with tarfile.open(tar) as t:
        try:
            t.extractall(os.path.join(out_dir, "tiles"), filter="data")
        except TypeError:  # Python without tarfile extraction filters
            t.extractall(os.path.join(out_dir, "tiles"))
    os.remove(tar)
    return pid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", default=os.path.join(REPO, "data", "xenium52"))
    ap.add_argument("--split", nargs="*", default=None, choices=["train", "val", "test"],
                    help="only these splits (default: all)")
    ap.add_argument("--samples", nargs="*", default=None, help="only these sample ids")
    ap.add_argument("--no_st", action="store_true", help="skip st/<id>.h5ad (not needed for training)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    snapshot_download(HF_REPO, repo_type="dataset", local_dir=args.out_dir, allow_patterns=META)
    index = pd.read_csv(os.path.join(args.out_dir, "all_patches.csv"))
    split = pd.read_csv(os.path.join(args.out_dir, "splits", "train_val_test_split.csv"))
    if args.split:
        split = split[split["split"].isin(args.split)]
    ids = split["id"].astype(str).tolist()
    if args.samples:
        unknown = sorted(set(args.samples) - set(ids))
        if unknown:
            raise SystemExit(f"unknown sample ids (or not in the chosen split): {unknown}")
        ids = [p for p in ids if p in set(args.samples)]
    n_files = (index.groupby("patient").size() * 2).to_dict()

    todo = [p for p in ids if not is_unpacked(args.out_dir, p, n_files[p])]
    patterns = [f"tiles/{p}.tar" for p in todo]
    if not args.no_st:
        patterns += [f"st/{p}.h5ad" for p in ids]
    print(f"{len(ids)} samples, {len(todo)} to download and unpack")
    if patterns:
        snapshot_download(HF_REPO, repo_type="dataset", local_dir=args.out_dir,
                          allow_patterns=patterns, max_workers=args.workers)

    with ThreadPoolExecutor(args.workers) as pool:
        for pid in pool.map(lambda p: unpack(args.out_dir, p), todo):
            print(f"  unpacked {pid}")
    bad = [p for p in ids if not is_unpacked(args.out_dir, p, n_files[p])]
    if bad:
        raise SystemExit(f"incomplete samples: {bad}")
    print(f"Done: {args.out_dir}")


if __name__ == "__main__":
    main()
