#!/usr/bin/env python3
"""
SPECTRE extraction.

Output per scan .npz:
  backbone_cls:   (N_crops, 1080) fp32 — teacher for VLA per-crop distillation
  crop_positions: (N_crops, 3)    int   — (x0, y0, z0) in resampled RAS voxels
  combiner_cls:   (1080,)         fp32 — global feature-combined CLS for global distillation
  native_spacing: (3,)            fp32 — (sx, sy, sz) mm
  native_shape:   (3,)            int   — original (X, Y, Z) in RAS
  resampled_shape:(3,)            int   — resampled (X, Y, Z) at TARGET_SPACING

Pipeline:
  1. Load nifti, canonicalize to RAS, float32
  2. Resample to TARGET_SPACING = (1, 1, 2) mm
  3. Clip HU to [-1000, 1000], scale to [0, 1]
  4. Right-pad to (128, 128, 64) multiples, tile into crops
  5. Run backbone per crop (CLS only) -> (1080,)
  6. Run feature_combiner on stacked (cls+patch_mean) tokens -> combiner CLS

Usage:
  python cvpr_challenge_vfm/extraction/spectre.py \
      --input-dir /path/to/FLARE/train_partN \
      --output-dir /path/to/output/flare_spectre_embeddings \
      --num-parts 8 --part-id $SLURM_ARRAY_TASK_ID
"""

import argparse
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from cvpr_challenge_vfm.utils.constants import (
    SPECTRE_CROP_SIZE,
    SPECTRE_HU_MAX,
    SPECTRE_HU_MIN,
    SPECTRE_TARGET_SPACING,
)


def load_model(device):
    from spectre import MODEL_CONFIGS, SpectreImageFeatureExtractor

    config = MODEL_CONFIGS["spectre-large-pretrained"]
    model = SpectreImageFeatureExtractor.from_config(config)
    return model.to(device).eval()


def load_and_preprocess(path):
    """Returns (resampled_volume_normalised [0,1], native_shape, native_spacing, resampled_shape)."""
    img = nib.load(str(path))
    ras = nib.as_closest_canonical(img)
    data = np.asarray(ras.get_fdata(dtype=np.float32))
    native_shape = np.asarray(data.shape, dtype=np.int32)
    native_spacing = np.asarray(ras.header.get_zooms()[:3], dtype=np.float32)

    scale = [s / t for s, t in zip(native_spacing, SPECTRE_TARGET_SPACING)]
    if any(abs(s - 1.0) > 0.01 for s in scale):
        new_size = [max(1, int(round(data.shape[i] * scale[i]))) for i in range(3)]
        vol_t = torch.from_numpy(data).unsqueeze(0).unsqueeze(0)
        vol_t = F.interpolate(
            vol_t, size=new_size, mode="trilinear", align_corners=False
        )
        data = vol_t.squeeze().numpy()

    data = np.clip(data, SPECTRE_HU_MIN, SPECTRE_HU_MAX)
    data = (data - SPECTRE_HU_MIN) / (SPECTRE_HU_MAX - SPECTRE_HU_MIN)
    resampled_shape = np.asarray(data.shape, dtype=np.int32)
    return data, native_shape, native_spacing, resampled_shape


def tile_volume(volume):
    """Right-pad then tile into 128x128x64 crops.
    Returns crops as (1, N, 128, 128, 64) tensor + (nx, ny, nz) grid + (N, 3) positions.
    """
    X, Y, Z = volume.shape
    ch, cw, cd = SPECTRE_CROP_SIZE
    pad_x = (ch - X % ch) % ch
    pad_y = (cw - Y % cw) % cw
    pad_z = (cd - Z % cd) % cd
    if pad_x or pad_y or pad_z:
        volume = np.pad(volume, ((0, pad_x), (0, pad_y), (0, pad_z)), mode="constant")
    X_p, Y_p, Z_p = volume.shape
    nx, ny, nz = X_p // ch, Y_p // cw, Z_p // cd

    crops = []
    positions = []
    for xi in range(nx):
        for yi in range(ny):
            for zi in range(nz):
                x0, y0, z0 = xi * ch, yi * cw, zi * cd
                crop = volume[x0 : x0 + ch, y0 : y0 + cw, z0 : z0 + cd]
                crops.append(torch.from_numpy(crop).float().unsqueeze(0))
                positions.append((x0, y0, z0))
    # Match the original layout: each crop (1, 128, 128, 64) -> stack to
    # (N, 1, 128, 128, 64) -> unsqueeze to (1, N, 1, 128, 128, 64).
    # Per-crop slicing is then `crops[0, i:i+1]` -> (1, 1, 128, 128, 64).
    crops_t = torch.stack(crops, dim=0).unsqueeze(0)  # (1, N, 1, 128, 128, 64)
    positions = np.asarray(positions, dtype=np.int32)  # (N, 3)
    return crops_t, (nx, ny, nz), positions


@torch.no_grad()
def extract_features(model, image_path, device, max_crops):
    volume, native_shape, native_spacing, resampled_shape = load_and_preprocess(
        image_path
    )
    crops, grid_size, positions = tile_volume(volume)  # (1, N, 128, 128, 64)
    n_crops = crops.shape[1]

    print(
        f"    Volume: {tuple(volume.shape)}, Grid: {grid_size}, Crops: {n_crops}",
        flush=True,
    )

    if n_crops > max_crops:
        print(
            f"    WARNING: {n_crops} crops exceeds max_crops={max_crops}, truncating",
            flush=True,
        )
        crops = crops[:, :max_crops]
        positions = positions[:max_crops]
        # adjust z-dimension of grid_size to reflect truncation (x*y is kept whole)
        nz_new = max_crops // (grid_size[0] * grid_size[1])
        grid_size = (grid_size[0], grid_size[1], max(1, nz_new))
        n_crops = crops.shape[1]

    crops = crops.to(device)

    # Per-crop backbone pass — collect CLS per crop; also stash cat(cls, patch_mean) for combiner.
    backbone = model.backbone
    per_crop_cls = []  # list of (1, 1, 1080)
    crop_features = []  # list of (1, 1, 2*1080) — for combiner
    for i in range(n_crops):
        single = crops[0, i : i + 1]  # (1, 1, 128, 128, 64)
        out = backbone(single)  # (1, 1+N_patch, 1080)
        cls_token = out[:, 0:1, :]  # (1, 1, 1080)
        patch_mean = out[:, 1:, :].mean(dim=1, keepdim=True)  # (1, 1, 1080)
        per_crop_cls.append(cls_token)
        crop_features.append(torch.cat([cls_token, patch_mean], dim=-1))

    backbone_cls = torch.cat(per_crop_cls, dim=1).squeeze(0)  # (N_crops, 1080)

    # Combiner over all crops -> single CLS
    crop_features = torch.cat(crop_features, dim=1)  # (1, N_crops, 2160)
    combiner = model.feature_combiner
    combiner_out = combiner(crop_features, grid_size=grid_size)  # (1, 1+N_crops, 1080)
    combiner_cls = combiner_out[0, 0, :]  # (1080,)

    return {
        "backbone_cls": backbone_cls.cpu().numpy().astype(np.float32),
        "combiner_cls": combiner_cls.cpu().numpy().astype(np.float32),
        "crop_positions": positions,
        "native_shape": native_shape,
        "native_spacing": native_spacing,
        "resampled_shape": resampled_shape,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument(
        "--scan-list",
        type=Path,
        default=None,
        help="Optional file with scan stems (one per line). Fall back to glob.",
    )
    ap.add_argument("--num-parts", type=int, default=1)
    ap.add_argument("--part-id", type=int, default=0)
    ap.add_argument("--max-crops", type=int, default=128)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    if args.scan_list and args.scan_list.exists():
        stems = [
            line.strip()
            for line in args.scan_list.read_text().splitlines()
            if line.strip()
        ]
        scans = [
            args.input_dir / (s if s.endswith(".nii.gz") else f"{s}.nii.gz")
            for s in stems
        ]
    else:
        scans = sorted(args.input_dir.glob("*.nii.gz"))

    if args.num_parts > 1:
        scans = scans[args.part_id :: args.num_parts]
    if args.limit:
        scans = scans[: args.limit]

    print(
        f"Device: {device}, Processing {len(scans)} scans (part {args.part_id}/{args.num_parts})",
        flush=True,
    )
    print("Loading SPECTRE model...", flush=True)
    model = load_model(device)
    print("Model loaded.", flush=True)

    n_done, n_skip, n_fail = 0, 0, 0
    for i, scan_path in enumerate(scans, 1):
        stem = scan_path.name.replace(".nii.gz", "")
        out_path = args.output_dir / f"{stem}.npz"
        if out_path.exists():
            n_skip += 1
            continue
        try:
            t0 = time.time()
            feats = extract_features(model, scan_path, device, args.max_crops)
            tmp_stem = out_path.parent / f".{out_path.stem}.tmp"
            np.savez_compressed(str(tmp_stem), **feats)
            (tmp_stem.parent / f"{tmp_stem.name}.npz").rename(out_path)
            dt = time.time() - t0
            print(
                f"  [{i}/{len(scans)}] {stem}: n_crops={feats['backbone_cls'].shape[0]}, time={dt:.1f}s",
                flush=True,
            )
            n_done += 1
        except Exception as e:
            n_fail += 1
            import traceback

            print(f"  ERROR on {stem}: {e}", flush=True, file=sys.stderr)
            traceback.print_exc()

    print(
        f"\nPart {args.part_id} done: {n_done} new, {n_skip} skipped, {n_fail} failed",
        flush=True,
    )


if __name__ == "__main__":
    main()
