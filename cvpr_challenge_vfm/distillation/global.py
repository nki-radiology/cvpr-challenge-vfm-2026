#!/usr/bin/env python3
import argparse
import socket
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cvpr_challenge_vfm.data import DistillationDataset
from cvpr_challenge_vfm.distillation.loss import cosine_distill_loss
from cvpr_challenge_vfm.models import VLAHead


def train(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, Host: {socket.gethostname()}")

    grid_dirs = args.grid_dirs.split(",")
    spectre_dirs = args.spectre_dirs.split(",")

    dataset = DistillationDataset(
        grid_dirs=grid_dirs,
        spectre_dirs=spectre_dirs,
        crop_depth_size=args.crop_depth,
        augment=True,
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

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_cos = 0.0
        n_batches = 0
        t0 = time.time()

        for grid, target in loader:
            grid = grid.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            pred = model(grid)
            loss = cosine_distill_loss(pred, target)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            total_cos += 1.0 - loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)
        avg_cos = total_cos / max(n_batches, 1)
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
                output_dir / "best_vla_head.pt",
            )

        if epoch % 10 == 0:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "loss": avg_loss,
                },
                output_dir / f"vla_head_ep{epoch}.pt",
            )

    print(f"\nTraining done. Best cos_sim: {1.0 - best_loss:.4f}")
    print(f"Checkpoint: {output_dir / 'best_vla_head.pt'}")


def main():
    parser = argparse.ArgumentParser(
        description="Train VLA head via SPECTRE CLS distillation"
    )
    parser.add_argument(
        "--grid-dirs",
        required=True,
        help="Comma-separated TAP-CT grid directories (.npz files)",
    )
    parser.add_argument(
        "--spectre-dirs",
        required=True,
        help="Comma-separated SPECTRE embedding directories (.h5 files)",
    )
    parser.add_argument("--output-dir", required=True, help="Checkpoint directory")
    parser.add_argument("--crop-depth", type=int, default=48)
    parser.add_argument("--hidden-dim", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
