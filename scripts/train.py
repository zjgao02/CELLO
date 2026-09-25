#!/usr/bin/env python
"""Train CELLO on 10X-Xenium-52.

One process per visible GPU (``torch.multiprocessing.spawn``). Settings follow
Appendix C of the paper: AdamW with separate encoder / head parameter groups,
cosine schedule over 200 epochs, fp16 autocast, gradient clipping at 1.0, and a
three-phase encoder schedule (frozen for the first 10% of epochs, linear LR
warm-up to ``lr_encoder_max`` over the next 30%, fully fine-tuned afterwards).
Validation runs at epoch 0 and every 5 epochs on rank 0; the checkpoint with
the highest mean gene-wise PCC over the validation slides is kept.

Example:
    CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train.py --config configs/cello_virchow2.yaml \
        --data_root data/xenium52 --output_dir checkpoints/cello_virchow2
"""

import argparse
import datetime
import json
import logging
import os
import random
import socket
import sys

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cello.dataset import build_split_datasets, collate_fn, read_gene_vocab  # noqa: E402
from cello.engine import validate_slides  # noqa: E402
from cello.model import CELLO  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

DEFAULTS = {
    # data
    "data_root": os.path.join(REPO, "data", "xenium52"),  # written by download_data.py
    "patch_index_csv": None,            # default: <data_root>/all_patches.csv
    "gene_vocab_csv": os.path.join(REPO, "data", "gene_vocab.csv"),
    "split_csv": os.path.join(REPO, "data", "splits", "train_val_test_split.csv"),
    "output_dir": "checkpoints/cello_virchow2",
    # model
    "vision_encoder": "virchow2",       # virchow2 | h0_mini | uni
    "cell_feature_mode": "cross_attn",  # cross_attn (CELLO) | grid (Grid baseline)
    "use_distance_bias": True,
    "model_dim": 768,
    "heads": 8,
    "dropout": 0.2,
    "img_size": 224,
    "max_cells_per_patch": 256,
    # loss (Eq. 5)
    "l_gene": 1.0,
    "l_pg": 0.5,
    # optimisation
    "epochs": 200,
    "batch_size_per_gpu": 64,
    "num_workers": 8,
    "lr_head": 2e-4,
    "weight_decay_head": 0.05,
    "lr_encoder": 5e-6,
    "lr_encoder_max": 2e-5,
    "weight_decay_encoder": 0.01,
    "freeze_encoder_ratio": 0.1,
    "gradual_unfreeze_ratio": 0.3,
    "grad_clip": 1.0,
    # "independent": each GPU process updates its own replica on its shard of the
    # data and rank 0 is checkpointed (the setting used for the paper).
    # "allreduce": standard DDP gradient averaging across GPUs.
    "grad_sync": "independent",
    # validation / checkpointing
    "val_every": 5,
    "val_batch_size": 64,
    "resume": True,
    "seed": 42,
}


# --------------------------------------------------------------------------
def setup_logging(rank, out_dir):
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    handlers = [logging.FileHandler(os.path.join(out_dir, "logs", f"train_{ts}_rank{rank}.log"))]
    if rank == 0:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format=f"%(asctime)s rank{rank} %(message)s", datefmt="%H:%M:%S")
    return logging.getLogger("cello")


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return str(s.getsockname()[1])


def save_checkpoint(path, model, optimizer, scheduler, epoch, best_pcc, config, union_genes):
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_pcc": best_pcc,
        "config": config,
        "union_genes": union_genes,
    }, path)


def set_encoder_trainable(model, flag):
    for p in model.encoder.parameters():
        p.requires_grad = flag


# --------------------------------------------------------------------------
def train_worker(rank, world_size, config):
    log = setup_logging(rank, config["output_dir"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size,
                            timeout=datetime.timedelta(hours=2))
    device = torch.device(f"cuda:{rank}")
    random.seed(config["seed"])
    np.random.seed(config["seed"] + rank)
    torch.manual_seed(config["seed"])

    # ---- data ----
    union_genes = read_gene_vocab(config["gene_vocab_csv"])
    union_map = {g: i for i, g in enumerate(union_genes)}
    ds = build_split_datasets(config, union_genes)
    ds_train, ds_val = ds["train"], ds["val"]
    log.info(f"tiles: train {len(ds_train)}, val {len(ds_val)}; genes {len(union_genes)}")

    bs = config["batch_size_per_gpu"]
    sampler = DistributedSampler(ds_train, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(ds_train, batch_size=bs, sampler=sampler, num_workers=config["num_workers"],
                        pin_memory=True, collate_fn=collate_fn, persistent_workers=True,
                        prefetch_factor=4)
    log.info(f"batch size {bs} per GPU x {world_size} GPUs")

    # ---- model ----
    model = CELLO(union_genes, config).to(device)
    log.info(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    start_epoch, best_pcc = 0, 0.0
    latest = os.path.join(config["output_dir"], "latest_model.pt")
    ckpt = None
    if config["resume"] and os.path.exists(latest):
        ckpt = torch.load(latest, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_pcc = ckpt.get("best_pcc", 0.0)
        log.info(f"resumed from {latest} at epoch {start_epoch} (best PCC {best_pcc:.4f})")

    sync = config["grad_sync"] == "allreduce"
    # find_unused_parameters: the encoder is frozen during the first phase.
    ddp = DDP(model, device_ids=[rank], find_unused_parameters=sync)
    net = ddp.module

    enc_ids = {id(p) for p in net.encoder.parameters()}
    enc_params = [p for p in net.parameters() if id(p) in enc_ids]
    head_params = [p for p in net.parameters() if id(p) not in enc_ids]
    optimizer = torch.optim.AdamW([
        {"params": enc_params, "lr": config["lr_encoder"], "weight_decay": config["weight_decay_encoder"]},
        {"params": head_params, "lr": config["lr_head"], "weight_decay": config["weight_decay_head"]},
    ])
    scaler = torch.amp.GradScaler("cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"], eta_min=1e-8)
    if ckpt is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        del ckpt

    E = config["epochs"]
    freeze_epochs = int(E * config["freeze_encoder_ratio"])
    warm_epochs = int(E * config["gradual_unfreeze_ratio"])
    log.info(f"encoder schedule: frozen <= epoch {freeze_epochs}, warm-up for {warm_epochs} epochs, "
             f"then lr {config['lr_encoder_max']:.1e}; gradient sync: {config['grad_sync']}")

    for epoch in range(start_epoch, E):
        ddp.train()
        sampler.set_epoch(epoch)
        if epoch <= freeze_epochs:
            set_encoder_trainable(net, False)
        elif epoch <= freeze_epochs + warm_epochs:
            set_encoder_trainable(net, True)
            progress = (epoch - freeze_epochs) / warm_epochs
            optimizer.param_groups[0]["lr"] = (config["lr_encoder"]
                                               + (config["lr_encoder_max"] - config["lr_encoder"]) * progress)
        else:
            set_encoder_trainable(net, True)
            optimizer.param_groups[0]["lr"] = config["lr_encoder_max"]

        for step, batch in enumerate(loader):
            with torch.amp.autocast("cuda"):
                out = ddp(batch, union_map) if sync else net.forward_batch(batch, union_map)
                loss = config["l_gene"] * out["l_gene"] + config["l_pg"] * out["l_pg"]
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(ddp.parameters(), config["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            if rank == 0 and (step + 1) % 100 == 0:
                log.info(f"epoch {epoch} step {step + 1}: loss {loss.item():.4f} "
                         f"(cell {out['l_gene'].item():.4f}, patch {out['l_pg'].item():.4f}) "
                         f"lr enc {optimizer.param_groups[0]['lr']:.2e} head {optimizer.param_groups[1]['lr']:.2e}")

        if epoch == 0 or (epoch + 1) % config["val_every"] == 0:
            if rank == 0:
                val_pcc, _ = validate_slides(net, ds_val, union_map, device,
                                             batch_size=config["val_batch_size"], log=log.info)
                log.info(f"epoch {epoch}: val gene PCC {val_pcc:.4f} (best {best_pcc:.4f})")
                if val_pcc > best_pcc:
                    best_pcc = val_pcc
                    save_checkpoint(os.path.join(config["output_dir"], "best_model.pt"),
                                    net, optimizer, scheduler, epoch, best_pcc, config, union_genes)
                    log.info(f"new best checkpoint at epoch {epoch}")
            if sync:
                dist.barrier()
        scheduler.step()
        # Saved after validation and the LR step, so a resumed run continues with the
        # current best score and the learning rate of the next epoch.
        if rank == 0:
            save_checkpoint(latest, net, optimizer, scheduler, epoch, best_pcc, config, union_genes)

    if rank == 0:
        log.info("training finished")
    dist.destroy_process_group()


# --------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "cello_virchow2.yaml"))
    ap.add_argument("--data_root")
    ap.add_argument("--output_dir")
    ap.add_argument("--vision_encoder", choices=["virchow2", "h0_mini", "uni"])
    ap.add_argument("--cell_feature_mode", choices=["cross_attn", "grid"])
    ap.add_argument("--no_distance_bias", action="store_true", help="ablation: drop the distance-decay bias")
    ap.add_argument("--l_pg", type=float, help="weight of the patch-level loss (lambda)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch_size_per_gpu", type=int)
    ap.add_argument("--grad_sync", choices=["independent", "allreduce"])
    ap.add_argument("--no_resume", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    config = dict(DEFAULTS)
    if args.config:
        with open(args.config) as f:
            config.update(yaml.safe_load(f) or {})
    for k in ("data_root", "output_dir", "vision_encoder", "cell_feature_mode", "l_pg", "epochs",
              "batch_size_per_gpu", "grad_sync"):
        v = getattr(args, k)
        if v is not None:
            config[k] = v
    if args.no_distance_bias:
        config["use_distance_bias"] = False
    if args.no_resume:
        config["resume"] = False
    if config["patch_index_csv"] is None:
        config["patch_index_csv"] = os.path.join(config["data_root"], "all_patches.csv")
    if not os.path.exists(config["patch_index_csv"]):
        raise SystemExit(f"{config['patch_index_csv']} not found; run scripts/download_data.py "
                         f"or pass --data_root")

    world_size = torch.cuda.device_count()
    if world_size == 0:
        raise SystemExit("CUDA GPUs are required for training")
    os.makedirs(config["output_dir"], exist_ok=True)
    with open(os.path.join(config["output_dir"], "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(json.dumps(config, indent=2))

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", find_free_port())
    mp.spawn(train_worker, args=(world_size, config), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
