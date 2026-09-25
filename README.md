# CELLO

**Towards Scalable Context-Aware Single-Cell Spatial Transcriptomics Prediction from Histology Images**


CELLO predicts the gene expression of every cell in an H&E whole-slide image from the image and the
cell locations. It runs one pathology-foundation-model forward pass per 224×224 tile, queries each
cell's feature at its exact position on the token map by grid sampling, and refines it with a
distance-decay cross-attention over the tile before decoding it into gene expression.

## Quick start

```bash
# 1. environment
conda create -n cello python=3.11 -y && conda activate cello
pip install -r requirements.txt

# 2. access to the backbone: request access at https://huggingface.co/paige-ai/Virchow2, then
huggingface-cli login

# 3. data (~40 GB) -> data/xenium52
python scripts/download_data.py

# 4. train (4 GPUs) -> checkpoints/cello_virchow2/best_model.pt
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train.py

# 5. evaluate on the test split -> checkpoints/cello_virchow2/eval_test.csv
python scripts/evaluate.py --checkpoint checkpoints/cello_virchow2/best_model.pt
```

Only the test split is needed for evaluation: `python scripts/download_data.py --split test`.
`--samples <id> ...` downloads individual samples.

## Pretrained model

The trained model (Virchow2 backbone) is available at
[huggingface.co/gaozijun/CELLO](https://huggingface.co/gaozijun/CELLO). Access is granted on
request on that page. Once approved, the tutorial downloads the model and one test sample, predicts
every cell and prints the gene-wise PCC:

```bash
huggingface-cli login
huggingface-cli download gaozijun/CELLO --local-dir cello_model
python cello_model/tutorial.py --model cello_model --sample NCBI879
```

## Data

**10X-Xenium-52** pairs 52 H&E whole-slide images with single-cell Xenium spatial transcriptomics
from [HEST-1k](https://github.com/mahmoodlab/HEST). It covers 12 organs and about 9.5M cells. The
preprocessed data are hosted at
[huggingface.co/datasets/gaozijun/cello_data](https://huggingface.co/datasets/gaozijun/cello_data).

Samples are split by slide. The test set has 6 in-distribution (ID) samples from organs seen in
training and 6 out-of-distribution (OOD) samples. Of the OOD samples, four come from organs that are
unseen in training and two from health conditions that are unseen in training.

| split | samples | organs | tiles | cells |
|---|---|---|---|---|
| train | 36 | Bowel, Breast, Kidney, Liver, Lung, Lymphoid, Pancreas, Skin | 381,775 | 5,862,560 |
| val | 4 | Bowel, Breast, Lung | 23,412 | 669,472 |
| test ID | 6 | Lung, Breast, Bowel, Skin, Pancreas, Lymphoid | 59,571 | 1,614,773 |
| test OOD | 6 | Brain, Bone, Heart, Ovary; Kidney, Liver | 55,644 | 1,383,418 |

`data/samples.csv` lists every sample with its organ, condition, split, ID/OOD group and source.

After `download_data.py`, the data directory looks like this:

```
data/xenium52/
  all_patches.csv                  one row per tile: patient, x_corner, y_corner, ..., img_path, npz_path, n_cells
  tiles/<id>/<id>_<x>_<y>.png      224x224 H&E tile; (x, y) is its top-left corner in the WSI
  tiles/<id>/<id>_<x>_<y>.npz      the cells whose centroid lies in the tile
  st/<id>.h5ad                     all cells of the sample (AnnData)
```

- **Tiles.** Each WSI is cut into non-overlapping 224×224 tiles, and a tile is kept if it contains at
  least one cell.
- **npz files.** Each one holds three arrays: `coords`, the tile-local (x, y) of each cell; `X`, the
  expression as `log1p` of counts normalised to 100 per cell; and `genes`, the gene names of the
  sample's Xenium panel.
- **h5ad files.** Each one stores the cell centroids in `obsm['spatial']`, the raw counts in
  `layers['counts']` and the same normalised expression in `X`.
- **Gene panels.** Panels differ between samples. The model predicts a shared vocabulary of 1,915
  genes (`data/gene_vocab.csv`), and the loss and metrics use only the genes measured on each
  sample.

## Training

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train.py --config configs/cello_virchow2.yaml
```

The default config trains for 200 epochs with 64 tiles per GPU. The encoder is frozen for the first
10% of epochs, warmed up over the next 30%, and fully fine-tuned afterwards. Every 5 epochs the model
is evaluated on the validation slides, and the best checkpoint is kept as `best_model.pt`. An
interrupted run resumes from `latest_model.pt` when restarted with the same `--output_dir`.

Virchow2 with 64 tiles per GPU needs 80 GB GPUs once the encoder is unfrozen. On smaller GPUs, lower
`--batch_size_per_gpu`.

Other settings:

| setting | option |
|---|---|
| H0-mini / UNI backbone | `--config configs/cello_h0mini.yaml` / `configs/cello_uni.yaml` |
| Grid baseline (no cross-attention) | `--config configs/grid_h0mini.yaml` |
| no distance-decay bias | `--no_distance_bias` |
| patch-loss weight | `--l_pg 0.25` |
| standard DDP gradient averaging | `--grad_sync allreduce` |

By default each GPU trains its own copy of the model on its share of the data, and the copy on
GPU 0 is validated and saved. This is how the paper models were trained. `--grad_sync allreduce`
averages gradients across GPUs instead.

## Evaluation

```bash
python scripts/evaluate.py --checkpoint checkpoints/cello_virchow2/best_model.pt --split test
```

Every cell of every test tile is predicted. For each slide and each measured gene, the script
computes the Pearson correlation (PCC) between predicted and measured expression across cells. It
reports the mean PCC over all genes, and over the top-k genes (k = 10, 50, 200) of three gene sets:

- **MPG**: all genes, ranked by PCC.
- **HVG**: the 200 most highly variable genes, ranked by PCC.
- **SVG**: the 200 most spatially variable genes, ranked by PCC.

The output CSV has one row per slide plus the ID and OOD means. A second CSV lists the PCC of every
gene. `--exclude_control_probes` drops Xenium control probes from all metrics.

## Inference on new slides

CELLO needs the H&E WSI and the cell centroids in WSI pixel coordinates, for example from a nucleus
segmentation model.

```bash
python scripts/predict_wsi.py --checkpoint checkpoints/cello_virchow2/best_model.pt \
    --wsi slide.tif --cells centroids.csv --x_col x --y_col y --id_col cell_id --out slide_pred.h5ad
```

The output AnnData holds the predicted expression of every cell over the 1,915-gene vocabulary;
`--genes` restricts it to a subset.

## Rebuilding the preprocessed data

This step is optional; `download_data.py` already provides the result.

```bash
python scripts/download_hest_wsis.py --out_dir /data/hest          # the 52 WSIs from HEST-1k
python scripts/make_patches.py --wsi_dir /data/hest/wsis --h5ad_dir data/xenium52/st \
    --out_dir data/xenium52 --workers 8
```

## Repository layout

```
cello/        model, dataset, inference engine, metrics, tiling
configs/      training configs
scripts/      download_data, train, evaluate, predict_wsi, make_patches, download_hest_wsis
tools/        compute_gene_rankings (HVG / SVG rankings stored in data/gene_rankings)
data/         splits, sample metadata, gene vocabulary, gene rankings
```

## Data licence

The preprocessed data are derived from HEST-1k and are released under its licence, CC BY-NC-SA 4.0.
The pretrained backbones are subject to the licences on their model cards.

## Acknowledgements

The data come from [HEST-1k](https://github.com/mahmoodlab/HEST), which collects public Xenium datasets
from 10x Genomics and NCBI GEO. We use the [Virchow2](https://huggingface.co/paige-ai/Virchow2),
[H0-mini](https://huggingface.co/bioptimus/H0-mini) and [UNI](https://huggingface.co/MahmoodLab/UNI)
foundation models through [timm](https://github.com/huggingface/pytorch-image-models).
