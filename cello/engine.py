"""Slide-level inference shared by validation (train.py) and evaluation (evaluate.py)."""

from collections import OrderedDict, defaultdict

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from .dataset import collate_fn, is_foreground_tile
from .metrics import slide_gene_pcc


class _WithForegroundFlag(torch.utils.data.Dataset):
    """Wraps a PatchDataset and marks background tiles (whole-slide validation rule)."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        item = self.ds[i]
        arr = np.asarray(Image.open(self.ds.img_paths[i]).convert("RGB"))
        item["keep"] = bool(is_foreground_tile(arr))
        return item


def _collate_keep(batch):
    keep = [b for b in batch if b.get("keep", True)]
    return collate_fn(keep) if keep else None


def slide_indices(dataset):
    groups = OrderedDict()
    for i, p in enumerate(dataset.patients):
        groups.setdefault(p, []).append(i)
    return groups


@torch.no_grad()
def predict_slide(model, dataset, indices, union_map, device, batch_size=64, num_workers=4,
                  filter_background=False, amp=True):
    """Run the model over the tiles ``indices`` of one slide.

    Returns (preds, gts): (n_cells, n_union_genes) arrays. With ``amp`` the
    predictions keep the fp16 dtype produced under autocast.
    """
    base = _WithForegroundFlag(dataset) if filter_background else dataset
    loader = DataLoader(Subset(base, indices), batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True,
                        collate_fn=_collate_keep if filter_background else collate_fn)
    preds, gts = [], []
    model.eval()
    for batch in loader:
        if batch is None:
            continue
        with torch.amp.autocast("cuda", enabled=amp and torch.device(device).type == "cuda"):
            out = model.forward_batch(batch, union_map, compute_preds=True)
        if out["union_logits"] is not None:
            preds.append(out["union_logits"].cpu().numpy())
            gts.append(out["val_cell_gt"].float().cpu().numpy())
    if not preds:
        return None, None
    return np.vstack(preds), np.vstack(gts)


@torch.no_grad()
def validate_slides(model, dataset, union_map, device, batch_size=64, num_workers=4, log=print):
    """Checkpoint-selection metric: mean over slides of the slide's mean gene-wise PCC.

    Equivalent to non-overlapping whole-slide sliding-window inference with
    stride 224: every cell of every foreground tile is predicted (no cell cap),
    in full precision.
    """
    max_cells = dataset.max_cells_per_patch
    dataset.max_cells_per_patch = None
    scores = {}
    try:
        for pid, idx in slide_indices(dataset).items():
            p, g = predict_slide(model, dataset, idx, union_map, device, batch_size,
                                 num_workers, filter_background=True, amp=False)
            if p is None:
                continue
            scores[pid] = slide_gene_pcc(p, g)
            log(f"  val {pid}: gene PCC = {scores[pid]:.4f} ({p.shape[0]} cells)")
    finally:
        dataset.max_cells_per_patch = max_cells
    return (float(np.mean(list(scores.values()))) if scores else 0.0), scores
