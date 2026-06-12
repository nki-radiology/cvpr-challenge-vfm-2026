#!/usr/bin/env python3
"""
Extract dense TAP-CT patch grids for FLARE pretraining scans.

Saves full-resolution grids (D', 28, 28, 768) as fp32 .npz files.
These grids are the input to the PatchConvAggregator contrastive
training pipeline.

Each .npz contains:
  - grid:    (D', 28, 28, 768) float32  — dense patch embeddings
  - poolers: (n_windows, 768) float32   — pooler_output per window

Typical grid size: ~240 MB per scan at fp32.
Total for 10k FLARE scans: ~2.4 TB.

Usage:
  python cvpr_challenge_vfm/extraction/tapct.py \
      --input-dir /path/to/FLARE/train_partN \
      --output-dir /path/to/output/flare_tapct_embeddings \
      --num-parts 8 --part-id $SLURM_ARRAY_TASK_ID
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cvpr_challenge_vfm.utils.constants import (
    DEFAULT_CLIP,
    DEFAULT_MEAN,
    DEFAULT_STD,
)
from cvpr_challenge_vfm.utils.preprocessing import (
    load_nifti_to_lps_dhw,
    pad_depth_to_multiple,
)

EMBED_DIM = 768
PATCH_SIZE = (4, 8, 8)
MODEL_WINDOW_Z = 12
STRIDE_Z = 4


def load_model(device):
    from transformers import AutoModel

    model = AutoModel.from_pretrained("fomofo/tap-ct-b-3d", trust_remote_code=True)
    return model.to(device).eval()


@torch.no_grad()
def extract_grid_and_poolers(
    model,
    volume: np.ndarray,
    device: torch.device,
    target_xy: int = 224,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract dense patch grid + per-window pooler outputs.

    Returns:
        grid:    (D', H', W', 768) float32 numpy
        poolers: (n_windows, 768) float32 numpy
    """
    pd, ph, pw = PATCH_SIZE
    D, H, W = volume.shape

    vol = np.clip(volume.astype(np.float32), DEFAULT_CLIP[0], DEFAULT_CLIP[1])
    vol_t = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)
    vol_t = F.interpolate(
        vol_t, size=(D, target_xy, target_xy), mode="trilinear", align_corners=False
    )
    vol_t = pad_depth_to_multiple(vol_t, multiple=pd)
    vol_t = (vol_t - DEFAULT_MEAN) / DEFAULT_STD
    vol_np = vol_t.squeeze(0).squeeze(0).numpy()

    D_p = vol_np.shape[0]
    grid_d = D_p // pd
    grid_h = target_xy // ph
    grid_w = target_xy // pw
    ppd = MODEL_WINDOW_Z // pd
    pph = target_xy // ph
    ppw = target_xy // pw

    feat_sum = torch.zeros(grid_d, grid_h, grid_w, EMBED_DIM, device=device)
    feat_cnt = torch.zeros(grid_d, grid_h, grid_w, 1, device=device)
    pooler_list = []

    z_positions = list(range(0, max(1, D_p - MODEL_WINDOW_Z + 1), STRIDE_Z))
    if z_positions and z_positions[-1] + MODEL_WINDOW_Z < D_p and D_p >= MODEL_WINDOW_Z:
        z_positions.append(D_p - MODEL_WINDOW_Z)
    if not z_positions:
        z_positions = [0]

    for z_start in z_positions:
        window = vol_np[z_start : z_start + MODEL_WINDOW_Z, :, :]
        if window.shape[0] < MODEL_WINDOW_Z:
            padded = np.zeros((MODEL_WINDOW_Z, target_xy, target_xy), dtype=np.float32)
            padded[: window.shape[0]] = window
            window = padded

        batch = torch.from_numpy(window).unsqueeze(0).unsqueeze(0).to(device)
        output = model(batch)

        tokens = output.last_hidden_state[0]
        expected = ppd * pph * ppw
        if tokens.shape[0] > expected:
            tokens = tokens[-expected:]
        grid = tokens.view(ppd, pph, ppw, EMBED_DIM)

        for pz in range(ppd):
            gz = z_start // pd + pz
            if gz >= grid_d:
                continue
            feat_sum[gz, :grid_h, :grid_w] += grid[pz]
            feat_cnt[gz, :grid_h, :grid_w] += 1

        pooler_list.append(output.pooler_output[0].cpu())

    feat_cnt = feat_cnt.clamp(min=1)
    grid_out = (feat_sum / feat_cnt).cpu().numpy()
    poolers_out = torch.stack(pooler_list).numpy()

    return grid_out, poolers_out


def main():
    parser = argparse.ArgumentParser(description="Extract FLARE TAP-CT grids")
    parser.add_argument(
        "--input-dir", type=str, required=True, help="FLARE train_part directory"
    )
    parser.add_argument(
        "--output-dir", type=str, required=True, help="Output dir for .npz files"
    )
    parser.add_argument("--target-xy", type=int, default=224)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-parts", type=int, default=1)
    parser.add_argument("--part-id", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scans = sorted(input_dir.glob("*.nii.gz"))
    if args.num_parts > 1:
        scans = [s for i, s in enumerate(scans) if i % args.num_parts == args.part_id]

    print(f"Device: {device}")
    print(f"Processing {len(scans)} scans (part {args.part_id}/{args.num_parts})")

    print("Loading TAP-CT model...")
    model = load_model(device)
    print("Model loaded.")

    for i, scan_path in enumerate(scans):
        stem = scan_path.name.replace("_0000.nii.gz", "").replace(".nii.gz", "")
        out_path = output_dir / f"{stem}.npz"

        if out_path.exists():
            continue

        t0 = time.time()
        try:
            volume = load_nifti_to_lps_dhw(scan_path)
            grid, poolers = extract_grid_and_poolers(
                model, volume, device, target_xy=args.target_xy
            )

            np.savez(str(out_path), grid=grid, poolers=poolers)

            elapsed = time.time() - t0
            grid_shape = grid.shape
            mb = out_path.stat().st_size / 1e6
            print(
                f"[{i + 1}/{len(scans)}] {stem}: "
                f"grid={grid_shape}, {mb:.0f}MB, {elapsed:.1f}s"
            )
        except Exception as e:
            print(f"  ERROR on {stem}: {e}")
            import traceback

            traceback.print_exc()
            continue

    print("Done.")


if __name__ == "__main__":
    main()
