#!/usr/bin/env python3
"""
Per-crop VLA distillation.

For each SPECTRE crop, match the student's VLA-head output on the corresponding
TAP-CT sub-grid to the teacher's per-crop backbone CLS.

Coordinate mapping:
  SPECTRE crops are defined at 1×1×2 mm (target spacing) in RAS orientation.
  TAP-CT grids are at native Z spacing with XY resized to 224, in LPS orientation.
  We map SPECTRE crop origin → physical mm → native RAS voxels → LPS voxels
  (flip X & Y) → resized XY voxels → TAP-CT grid indices.
"""

import argparse
import random
import socket
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from cvpr_challenge_vfm.data import PerCropDistillDataset
from cvpr_challenge_vfm.distillation.loss import cosine_distill_loss
from cvpr_challenge_vfm.models import VLAHead
from cvpr_challenge_vfm.utils.distributed import (
    all_reduce_mean,
    ddp_cleanup,
    ddp_setup,
    ddp_world,
    is_main,
    model_to_save,
)


def train(args):
    world_size, rank, local_rank = ddp_world()
    is_ddp = world_size > 1
    main = is_main(rank)

    if is_ddp:
        ddp_setup(rank, local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "GPU required"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if main:
        print(
            f"Device: {device}, Host: {socket.gethostname()}, "
            f"WORLD_SIZE={world_size}, RANK={rank}, LOCAL_RANK={local_rank}",
            flush=True,
        )

    grid_dirs = [s for s in args.grid_dirs.split(",") if s]
    target_dirs = [s for s in args.target_dirs.split(",") if s]

    val_stems = None
    if args.val_stems:
        val_stems = set(Path(args.val_stems).read_text().split())

    train_filter = None
    if val_stems:
        all_stems = set()
        for td in target_dirs:
            for p in Path(td).glob("*.npz"):
                all_stems.add(p.stem)
        train_filter = all_stems - val_stems
        if main:
            print(
                f"Val stems: {len(val_stems)} | Train stems: {len(train_filter)}",
                flush=True,
            )

    train_ds = PerCropDistillDataset(
        grid_dirs,
        target_dirs,
        pad_d=args.pad_d,
        pad_h=args.pad_h,
        pad_w=args.pad_w,
        stem_filter=train_filter,
        crops_per_scan=args.crops_per_scan,
    )
    val_ds = None
    if val_stems:
        val_ds = PerCropDistillDataset(
            grid_dirs,
            target_dirs,
            pad_d=args.pad_d,
            pad_h=args.pad_h,
            pad_w=args.pad_w,
            stem_filter=val_stems,
            crops_per_scan=args.crops_per_scan,
        )

    if is_ddp:
        train_sampler = DistributedSampler(
            train_ds,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            drop_last=True,
            seed=args.seed,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            sampler=train_sampler,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=(args.num_workers > 0),
        )
    else:
        train_sampler = None
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=(args.num_workers > 0),
        )

    val_loader = None
    if val_ds is not None:
        if is_ddp:
            val_sampler = DistributedSampler(
                val_ds,
                num_replicas=world_size,
                rank=rank,
                shuffle=False,
                drop_last=False,
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=args.batch_size,
                sampler=val_sampler,
                num_workers=max(2, args.num_workers // 2),
                pin_memory=True,
            )
        else:
            val_loader = DataLoader(
                val_ds,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=max(2, args.num_workers // 2),
                pin_memory=True,
            )

    model = VLAHead(in_channels=768, hidden=args.hidden_dim, out_dim=1080).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    if is_ddp:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    if main:
        print(f"VLAHead params: {n_params / 1e6:.1f}M", flush=True)
        print(
            f"Batches per epoch (per rank): {len(train_loader)} | "
            f"effective batch: {args.batch_size * world_size}",
            flush=True,
        )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    output_dir = Path(args.output_dir)
    if main:
        output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        total_loss, total_cos, n = 0.0, 0.0, 0
        t0 = time.time()
        for i, (sub, target) in enumerate(train_loader):
            sub = sub.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            pred = model(sub)
            loss = cosine_distill_loss(pred, target).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_v = loss.detach()
            total_loss += loss_v.item()
            total_cos += 1.0 - loss_v.item()
            n += 1
            if main and (i + 1) % 100 == 0:
                rate = n / (time.time() - t0)
                eta = (len(train_loader) - i - 1) / max(rate, 1e-9)
                print(
                    f"  ep{epoch} batch {i + 1}/{len(train_loader)}: "
                    f"loss={total_loss / n:.4f} cos={total_cos / n:.4f} "
                    f"rate={rate:.1f}/s eta={eta:.0f}s",
                    flush=True,
                )
        scheduler.step()

        # Aggregate train metrics across ranks
        tr_loss_t = torch.tensor(total_loss / max(n, 1), device=device)
        tr_cos_t = torch.tensor(total_cos / max(n, 1), device=device)
        tr_loss = all_reduce_mean(tr_loss_t).item()
        tr_cos = all_reduce_mean(tr_cos_t).item()
        if main:
            print(
                f"[ep{epoch}] train_loss={tr_loss:.4f} train_cos={tr_cos:.4f} "
                f"time={(time.time() - t0) / 60:.1f}min",
                flush=True,
            )

        val_loss = val_cos = None
        if val_loader is not None:
            model.eval()
            with torch.no_grad():
                v_loss, v_cos, vn = 0.0, 0.0, 0
                for sub, target in val_loader:
                    sub = sub.to(device, non_blocking=True)
                    target = target.to(device, non_blocking=True)
                    pred = model(sub)
                    val_cos_loss = cosine_distill_loss(pred, target).mean()
                    v_loss += val_cos_loss.item()
                    v_cos += 1.0 - val_cos_loss.item()
                    vn += 1
            v_loss_t = torch.tensor(v_loss / max(vn, 1), device=device)
            v_cos_t = torch.tensor(v_cos / max(vn, 1), device=device)
            val_loss = all_reduce_mean(v_loss_t).item()
            val_cos = all_reduce_mean(v_cos_t).item()
            if main:
                print(
                    f"[ep{epoch}] val_loss={val_loss:.4f} val_cos={val_cos:.4f}",
                    flush=True,
                )

        # Checkpointing — rank 0 only
        if main:
            tracked = val_loss if val_loss is not None else tr_loss
            if tracked < best_val:
                best_val = tracked
                ckpt = {
                    "epoch": epoch,
                    "model_state": model_to_save(model).state_dict(),
                    "loss": float(tracked),
                    "cos_sim": float(val_cos if val_cos is not None else tr_cos),
                    "args": vars(args),
                }
                torch.save(ckpt, output_dir / "best_vla_head_per_crop.pt")
                print(f"  -> new best (tracked={tracked:.4f})", flush=True)

        if is_ddp:
            dist.barrier()  # keep ranks aligned epoch-by-epoch

    if main:
        ckpt = {
            "epoch": args.epochs,
            "model_state": model_to_save(model).state_dict(),
            "args": vars(args),
        }
        torch.save(ckpt, output_dir / "last_vla_head_per_crop.pt")

    ddp_cleanup()


def main():
    p = argparse.ArgumentParser(description="Train per-crop VLA distillation head")
    p.add_argument(
        "--grid-dirs",
        required=True,
        help="Comma-separated TAP-CT grid directories (.npz with 'grid' key)",
    )
    p.add_argument(
        "--target-dirs",
        required=True,
        help="Comma-separated SPECTRE per-crop directories (.npz with backbone_cls)",
    )
    p.add_argument("--output-dir", required=True)
    p.add_argument(
        "--val-stems",
        default=None,
        help="Optional file listing held-out scan stems for validation",
    )
    p.add_argument("--pad-d", type=int, default=16)
    p.add_argument("--pad-h", type=int, default=16)
    p.add_argument("--pad-w", type=int, default=16)
    p.add_argument("--hidden-dim", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument(
        "--crops-per-scan",
        type=int,
        default=5,
        help="Crop samples per scan per epoch (oversampling factor).",
    )
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
