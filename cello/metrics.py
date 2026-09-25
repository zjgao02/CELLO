"""Evaluation metrics (per-slide).

For every test slide we compute gene-wise Pearson correlation between predicted
and measured expression over all cells, then report the mean PCC of three
top-k gene subsets (k = 10, 50, 200):

* MPG: the k most predictive genes (all measured genes ranked by PCC).
* HVG: candidate pool = the ``hvg_pool`` most highly variable genes of the slide
  (Seurat v3 on raw counts); the pool is then ranked by PCC and the top k kept.
* SVG: same, with the pool ranked by Moran's I (squidpy, 10-NN graph on at
  most 50k cells).

``hvg_pool = svg_pool = 200`` in the paper. Xenium panels have 300-500 genes,
so a pool larger than the panel makes HVG identical to MPG.
"""

import numpy as np
from scipy.stats import pearsonr

# Xenium QC / control probes. They are part of the union vocabulary (as in the
# paper) and are kept by default; pass ``exclude_control_probes=True`` to drop
# them from every metric.
CONTROL_PROBE_PATTERNS = ("negcontrolprobe", "negcontrolcodeword", "unassignedcodeword",
                          "deprecatedcodeword", "blank", "antisense_")


def is_control_probe(gene_name) -> bool:
    g = str(gene_name).lower()
    return any(p in g for p in CONTROL_PROBE_PATTERNS)


# --------------------------------------------------------------------------
# gene-wise metrics
# --------------------------------------------------------------------------
def compute_all_metrics(preds, gts, union_genes, exclude_control_probes=False):
    """preds / gts: (n_cells, n_union_genes) float arrays.

    Genes with fewer than 10 cells or constant ground truth are skipped (they are
    not measured on this slide). A constant prediction gets PCC 0.
    """
    n_cells, n_genes = preds.shape
    gene_pcc, gene_mse, gene_mae = {}, {}, {}
    for g in range(min(n_genes, len(union_genes))):
        name = union_genes[g]
        if exclude_control_probes and is_control_probe(name):
            continue
        p, t = preds[:, g].astype(np.float32), gts[:, g]  # exact for fp16 predictions
        m = ~(np.isnan(p) | np.isnan(t))
        pc, tc = p[m], t[m]
        if len(pc) < 10:
            continue
        gene_mse[name] = float(np.mean((pc - tc) ** 2))
        gene_mae[name] = float(np.mean(np.abs(pc - tc)))
        if np.std(tc) > 0:
            if np.std(pc) > 0:
                r, _ = pearsonr(pc, tc)
                gene_pcc[name] = 0.0 if (np.isnan(r) or np.isinf(r)) else float(r)
            else:
                gene_pcc[name] = 0.0

    # cell-wise PCC over genes active in either vector
    cell_pccs = []
    for i in range(n_cells):
        m = (preds[i] > 0) | (gts[i] > 0)
        if m.sum() > 5:
            r, _ = pearsonr(preds[i][m], gts[i][m])
            if not np.isnan(r):
                cell_pccs.append(float(r))

    pf, gf = preds.flatten(), gts.flatten()
    mf = (pf > 0) | (gf > 0)
    flatten_pcc = 0.0
    if mf.sum() > 100:
        r, _ = pearsonr(pf[mf], gf[mf])
        if not np.isnan(r):
            flatten_pcc = float(r)

    return {
        "gene_pcc_dict": gene_pcc,
        "gene_mse_dict": gene_mse,
        "gene_mae_dict": gene_mae,
        "gene_pcc": float(np.mean(list(gene_pcc.values()))) if gene_pcc else 0.0,
        "cell_pcc": float(np.mean(cell_pccs)) if cell_pccs else 0.0,
        "flatten_pcc": flatten_pcc,
        "n_cells": n_cells,
        "valid_genes": len(gene_pcc),
    }


def slide_gene_pcc(preds, gts):
    """Mean gene-wise PCC used for checkpoint selection during training.

    Genes whose ground truth or prediction is constant yield NaN and are skipped.
    """
    vals = []
    with np.errstate(all="ignore"):
        for g in range(preds.shape[1]):
            x, y = gts[:, g], preds[:, g]
            m = ~(np.isnan(x) | np.isnan(y))
            if m.sum() >= 2:
                if np.std(x[m]) == 0 or np.std(y[m]) == 0:
                    continue
                r, _ = pearsonr(x[m], y[m])
                if not np.isnan(r):
                    vals.append(r)
    return float(np.mean(vals)) if vals else 0.0


# --------------------------------------------------------------------------
# gene subsets
# --------------------------------------------------------------------------
def _subset(gene_pcc, ranking, k):
    top = [g for g in ranking if g in gene_pcc][:k]
    return (float(np.mean([gene_pcc[g] for g in top])) if top else np.nan), len(top)


def add_subset_metrics(result, rankings, k_values=(10, 50, 200), hvg_pool=200, svg_pool=200):
    """Add ``mp_pcc_k``, ``hvg_pcc_k``, ``svg_pcc_k`` to ``result`` in place.

    rankings: {"hvg": [...], "svg": [...]} gene lists in descending HVG rank /
    Moran's I, as returned by :func:`compute_hvg_ranking` / :func:`compute_svg_ranking`.
    """
    gpd = result["gene_pcc_dict"]
    by_pcc = sorted(gpd, key=gpd.get, reverse=True)
    for k in k_values:
        result[f"mp_pcc_{k}"], result[f"mp_n_{k}"] = _subset(gpd, by_pcc, k)

    for key, pool in (("hvg", hvg_pool), ("svg", svg_pool)):
        genes = (rankings or {}).get(key) or []
        if not genes:
            continue
        pool_genes = set(genes[:pool])
        ranked = sorted([g for g in pool_genes if g in gpd], key=lambda g: gpd[g], reverse=True)
        result[f"_{key}_pool_size"] = len(ranked)
        for k in k_values:
            result[f"{key}_pcc_{k}"], result[f"{key}_n_{k}"] = _subset(gpd, ranked, k)
    return result


# --------------------------------------------------------------------------
# HVG / SVG rankings from the ground-truth AnnData of a slide
# --------------------------------------------------------------------------
def compute_hvg_ranking(adata, exclude_control_probes=False):
    import scanpy as sc
    ad = adata.copy()
    if exclude_control_probes:
        ad = ad[:, [g for g in ad.var_names if not is_control_probe(g)]].copy()
    ad2 = ad.copy()
    if "counts" in ad.layers:
        ad.X = ad.layers["counts"].copy()
    try:
        sc.pp.highly_variable_genes(ad, flavor="seurat_v3", n_top_genes=ad.n_vars)
        if "highly_variable_rank" in ad.var.columns:
            df = ad.var[["highly_variable_rank"]].dropna()
            return df.sort_values("highly_variable_rank").index.tolist()
    except Exception:
        pass
    if "counts" in ad2.layers:
        ad2.X = ad2.layers["counts"].copy()
    sc.pp.normalize_total(ad2)
    sc.pp.log1p(ad2)
    sc.pp.highly_variable_genes(ad2, flavor="seurat")
    col = "dispersions_norm" if "dispersions_norm" in ad2.var.columns else "variances_norm"
    return ad2.var.sort_values(col, ascending=False).index.tolist()


def compute_svg_ranking(adata, max_cells=50000, exclude_control_probes=False, n_jobs=-1):
    import scanpy as sc
    import squidpy as sq
    ad = adata.copy()
    if exclude_control_probes:
        ad = ad[:, [g for g in ad.var_names if not is_control_probe(g)]].copy()
    if "spatial" not in ad.obsm:
        raise KeyError("adata.obsm['spatial'] is required for SVG ranking")
    if "counts" in ad.layers:
        ad.X = ad.layers["counts"].copy()
    sc.pp.normalize_total(ad)
    sc.pp.log1p(ad)
    if ad.n_obs > max_cells:
        sc.pp.subsample(ad, n_obs=max_cells)
    sq.gr.spatial_neighbors(ad, coord_type="generic", n_neighs=10)
    sq.gr.spatial_autocorr(ad, mode="moran", n_jobs=n_jobs)
    return ad.uns["moranI"].sort_values("I", ascending=False).index.tolist()
