"""Patch dataset for CELLO.

Each record is one 224x224 H&E tile (PNG) plus an ``.npz`` file with the cells
whose centroid falls inside the tile:

    coords : (n_cells, 2) float32, tile-local pixel coordinates (x, y)
    X      : (n_cells, n_panel_genes) float32, log1p(normalize_total(counts, 100))
    genes  : (n_panel_genes,) str, the sample's Xenium panel

Expression is scattered into the union gene vocabulary; genes that are not on
a sample's panel stay zero and are excluded from the loss (see ``model.py``).
"""

import os
import random
import warnings
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def read_gene_vocab(path: str) -> List[str]:
    df = pd.read_csv(path)
    col = "gene" if "gene" in df.columns else df.columns[0]
    return df[col].astype(str).tolist()


def to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL -> (3, H, W) float32 in [0, 1]."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1))


def augment_image_and_positions(img: torch.Tensor, rel_xy: torch.Tensor, size: int):
    """Random horizontal / vertical flips (cell coordinates flipped accordingly)
    and mild brightness / contrast jitter. Training split only."""
    if random.random() < 0.5:
        img = TF.hflip(img)
        rel_xy = rel_xy.clone()
        rel_xy[:, 0] = (size - 1) - rel_xy[:, 0]
    if random.random() < 0.5:
        img = TF.vflip(img)
        rel_xy = rel_xy.clone()
        rel_xy[:, 1] = (size - 1) - rel_xy[:, 1]
    if random.random() < 0.5:
        pil = TF.to_pil_image(img.clamp(0, 1))
        pil = TF.adjust_brightness(pil, 0.9 + 0.2 * random.random())
        pil = TF.adjust_contrast(pil, 0.9 + 0.2 * random.random())
        img = TF.to_tensor(pil)
    return img, rel_xy


def is_foreground_tile(img_uint8: np.ndarray, lo=10, hi=250, min_std=5) -> bool:
    """Background filter used by whole-slide validation (mean in [lo, hi], std >= min_std)."""
    return lo <= img_uint8.mean() <= hi and img_uint8.std() >= min_std


def collate_fn(batch):
    """Pad a variable number of cells per tile; ``cell_mask`` marks real cells."""
    imgs = torch.stack([b["img"] for b in batch])
    n_cells = [b["n_cells"] for b in batch]
    max_n = max(n_cells)
    B = len(batch)
    n_genes = batch[0]["genes_target"].shape[-1]

    cell_xy_pad = torch.zeros(B, max_n, 2)
    genes_target_pad = torch.zeros(B, max_n, n_genes)
    cell_mask = torch.zeros(B, max_n, dtype=torch.bool)
    for i, b in enumerate(batch):
        n = b["n_cells"]
        cell_xy_pad[i, :n] = b["cell_xy"][:n]
        genes_target_pad[i, :n] = b["genes_target"][:n]
        cell_mask[i, :n] = True

    return {
        "img": imgs,
        "cell_xy": cell_xy_pad,
        "genes_target": genes_target_pad,
        "cell_mask": cell_mask,
        "n_cells": n_cells,
        "S_genes": batch[0]["S_genes"],
        "patient": [b["patient"] for b in batch],
    }


# --------------------------------------------------------------------------
# index / split
# --------------------------------------------------------------------------
def load_patch_index(patch_index_csv: str, split_csv: Optional[str], split: Optional[str],
                     data_root: Optional[str] = None,
                     patients: Optional[List[str]] = None) -> pd.DataFrame:
    """Read the tile index and keep the tiles of one split (or of given patients).

    Relative ``img_path`` / ``npz_path`` entries are resolved against
    ``data_root`` (default: the directory of the index CSV). Patients that are
    missing from ``split_csv`` are dropped rather than silently assigned to train.
    """
    df = pd.read_csv(patch_index_csv)
    df["patient"] = df["patient"].astype(str)
    root = data_root if data_root is not None else os.path.dirname(os.path.abspath(patch_index_csv))
    for col in ("img_path", "npz_path"):
        df[col] = [p if os.path.isabs(p) else os.path.join(root, p) for p in df[col].astype(str)]

    if patients is not None:
        return df[df["patient"].isin(set(map(str, patients)))].reset_index(drop=True)

    if split is not None and split_csv is not None:
        sdf = pd.read_csv(split_csv, usecols=["id", "split"])
        sdf["id"] = sdf["id"].astype(str)
        mapping = dict(zip(sdf["id"], sdf["split"]))
        assigned = df["patient"].map(mapping)
        unlisted = sorted(df.loc[assigned.isna(), "patient"].unique())
        if unlisted:
            warnings.warn(f"{len(unlisted)} patients in the index are not listed in "
                          f"{split_csv} and are ignored: {unlisted}")
        df = df[assigned == split]
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
class PatchDataset(Dataset):
    """Tiles of one split.

    Args:
        max_cells_per_patch: tiles with more cells are randomly subsampled
            (training default 256; ``None`` keeps every cell).
        augment: flips + colour jitter (training only).
    """

    def __init__(self, index_df: pd.DataFrame, union_genes: List[str], img_size: int = 224,
                 max_cells_per_patch: Optional[int] = 256, augment: bool = False):
        self.df = index_df.reset_index(drop=True)
        self.union_genes = list(union_genes)
        self.n_genes = len(self.union_genes)
        self.union_map = {g: i for i, g in enumerate(self.union_genes)}
        self.img_size = img_size
        self.max_cells_per_patch = max_cells_per_patch
        self.augment = augment
        self.img_paths = self.df["img_path"].values
        self.npz_paths = self.df["npz_path"].values
        self.patients = self.df["patient"].astype(str).values
        self._gene_idx_cache = {}

    def __len__(self):
        return len(self.img_paths)

    def _get_gene_mapping(self, patch_genes):
        """(src, dst) index arrays such that union_X[:, dst] = X[:, src]."""
        if patch_genes in self._gene_idx_cache:
            return self._gene_idx_cache[patch_genes]
        src, dst = [], []
        for i, g in enumerate(patch_genes):
            j = self.union_map.get(g)
            if j is not None:
                src.append(i)
                dst.append(j)
        res = (np.array(src, dtype=np.intp), np.array(dst, dtype=np.intp))
        self._gene_idx_cache[patch_genes] = res
        return res

    def load_cells(self, idx):
        with np.load(self.npz_paths[idx]) as data:
            coords = data["coords"].astype(np.float32)
            X = data["X"].astype(np.float32)
            genes = tuple(str(g) for g in data["genes"])
        return coords, X, genes

    def __getitem__(self, idx):
        img = to_tensor(Image.open(self.img_paths[idx]).convert("RGB"))
        coords, X, patch_genes = self.load_cells(idx)
        n_cells = coords.shape[0]

        if self.max_cells_per_patch is not None and n_cells > self.max_cells_per_patch:
            sel = np.random.choice(n_cells, self.max_cells_per_patch, replace=False)
            coords, X = coords[sel], X[sel]
            n_cells = self.max_cells_per_patch

        if n_cells == 0:
            coords = np.array([[self.img_size // 2, self.img_size // 2]], dtype=np.float32)
            n_cells = 1
            genes_target = torch.zeros(1, self.n_genes)
        else:
            src_idx, dst_idx = self._get_gene_mapping(patch_genes)
            union_X = np.zeros((n_cells, self.n_genes), dtype=np.float32)
            if len(src_idx) > 0:
                union_X[:, dst_idx] = X[:, src_idx]
            genes_target = torch.from_numpy(union_X)

        rel_xy = torch.from_numpy(coords)
        if self.augment:
            img, rel_xy = augment_image_and_positions(img, rel_xy, self.img_size)

        return {
            "img": img,
            "cell_xy": rel_xy,
            "genes_target": genes_target,
            "S_genes": self.union_genes,
            "n_cells": n_cells,
            "patient": self.patients[idx],
        }


def build_split_datasets(config: dict, union_genes: List[str]):
    """Train / val / test datasets from ``config``."""
    common = dict(patch_index_csv=config["patch_index_csv"], split_csv=config["split_csv"],
                  data_root=config.get("data_root"))
    img_size = config.get("img_size", 224)
    max_cells = config.get("max_cells_per_patch", 256)
    out = {}
    for split in ("train", "val", "test"):
        df = load_patch_index(split=split, **common)
        out[split] = PatchDataset(df, union_genes, img_size=img_size,
                                  max_cells_per_patch=max_cells, augment=(split == "train"))
    return out
