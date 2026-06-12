#!/usr/bin/env python3
"""
Per-crop VLA distillation (Option A).

For each SPECTRE crop, match the student's VLA-head output on the corresponding
TAP-CT sub-grid to the teacher's per-crop backbone CLS.

Coordinate mapping:
  SPECTRE crops are defined at 1×1×2 mm (target spacing) in RAS orientation.
  TAP-CT grids are at native Z spacing with XY resized to 224, in LPS orientation.
  We map SPECTRE crop origin → physical mm → native RAS voxels → LPS voxels
  (flip X & Y) → resized XY voxels → TAP-CT grid indices.

Student architecture: same VLAHead as AMOS-only distillation (3D CNN + head),
but at inference we apply it per crop (on sub-grids) and aggregate.
"""

import argparse
import socket
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cvpr_challenge_vfm.data import PerCropDistillDataset
from cvpr_challenge_vfm.distillation.loss import cosine_distill_loss
from cvpr_challenge_vfm.models import VLAHead


def train(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, Host: {socket.gethostname()}")

    grid_dirs = args.grid_dirs.split(",")
    target_dirs = args.target_dirs.split(",")

    dataset = PerCropDistillDataset(
        grid_dirs=grid_dirs,
        target_dirs=target_dirs,
        pad_to=(args.pad_d, args.pad_h, args.pad_w),
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    model = VLAHead(
        in_channels=768,
        hidden=args.hidden_dim,
        out_dim=1080,
    ).to(device)

    params = sum(p.numel() for p in model.parameters())
    print(f"VLAHead params: {params / 1e6:.1f}M")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    n_batches_per_epoch = len(loader)
    print(f"Batches per epoch: {n_batches_per_epoch}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, total_cos, n_b = 0.0, 0.0, 0
        t0 = time.time()
        t_last = t0

        for i, (sub_grid, target) in enumerate(loader):
            sub_grid = sub_grid.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            # Simulate bf16 inference precision during training
            if args.simulate_bf16:
                sub_grid = sub_grid.to(torch.bfloat16).to(torch.float32)

            pred = model(sub_grid)
            loss = cosine_distill_loss(pred, target)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            total_cos += 1.0 - loss.item()
            n_b += 1

            # Per-100-batch progress log
            if (i + 1) % 100 == 0:
                now = time.time()
                rate = 100 / (now - t_last)
                t_last = now
                running_loss = total_loss / n_b
                running_cos = total_cos / n_b
                eta_s = (n_batches_per_epoch - i - 1) / rate if rate > 0 else 0
                print(
                    f"  ep{epoch} batch {i + 1}/{n_batches_per_epoch}: "
                    f"loss={running_loss:.4f} cos={running_cos:.4f} "
                    f"rate={rate:.1f}/s eta={eta_s:.0f}s",
                    flush=True,
                )

        scheduler.step()
        avg_loss = total_loss / max(n_b, 1)
        avg_cos = total_cos / max(n_b, 1)
        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:3d}/{args.epochs}: "
            f"loss={avg_loss:.4f}, cos_sim={avg_cos:.4f}, lr={lr:.2e}, time={elapsed:.0f}s"
        )

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "loss": avg_loss,
                    "cos_sim": avg_cos,
                    "args": vars(args),
                },
                output_dir / "best_vla_head_per_crop.pt",
            )

    print(f"\nBest cos_sim: {1.0 - best_loss:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--grid-dirs", required=True, help="Comma-separated TAP-CT grid dirs"
    )
    parser.add_argument(
        "--target-dirs", required=True, help="Comma-separated per-crop target dirs"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--pad-d",
        type=int,
        default=16,
        help="Fixed depth padding for sub-grids (for batching)",
    )
    parser.add_argument("--pad-h", type=int, default=16)
    parser.add_argument("--pad-w", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=384)
    parser.add_argument(
        "--simulate-bf16",
        action="store_true",
        help="Quantize sub_grid to bf16 and back to fp32 before forward. "
        "Matches the distribution the head sees at bf16-autocast inference.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
