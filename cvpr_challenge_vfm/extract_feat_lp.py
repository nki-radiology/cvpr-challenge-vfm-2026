#!/usr/bin/env python3
"""
TAP-CT v6 = v2.1 + v4 v2 global VLA head + v5.3 per-crop VLA head.

Combines both distilled heads:
  - Global head (cos_sim 0.959, trained on SPECTRE combiner_cls): runs once on full grid → 1080-dim
  - Per-crop head (cos_sim 0.887, trained on SPECTRE backbone_cls per 128×128×64 mm crop):
    * ROI: single SPECTRE-FOV crop centered on mask centroid → 1080-dim
    * Non-ROI: full-scan tiling, mean+max → 2160-dim

Feature dims:
  ROI:     9232 (v2.1) + 1080 (global) + 1080 (per-crop centered) = 11,392
  Non-ROI: 8464 (v2.1) + 1080 (global) + 2160 (per-crop mean+max) = 11,704

Single foundation model (TAP-CT). Rules 7 & 8 compliant.
"""

import argparse
import os
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import center_of_mass

from cvpr_challenge_vfm.models import VLAHead
from cvpr_challenge_vfm.utils.aggregation import (
    context_ring_pool,
    depth_binned_pool,
    hu_statistics,
    max_pool,
    mean_pool,
    multiscale_at_center,
    pooler_aggregate,
    std_pool,
    topk_pool,
    vla_per_crop_aggregate,
)
from cvpr_challenge_vfm.utils.constants import (
    DEFAULT_CLIP,
    DEFAULT_MEAN,
    DEFAULT_STD,
    EMBED_DIM,
    MODEL_WINDOW_Z,
    PATCH_SIZE,
    SCALES,
    STRIDE_Z,
    TARGET_XY,
)
from cvpr_challenge_vfm.utils.helpers import (
    dilate_mask_grid,
    grid_tile_sizes,
    l2norm,
    mask_center_grid,
    read_native_spacing,
)
from cvpr_challenge_vfm.utils.preprocessing import (
    load_nifti_to_lps_dhw,
    pad_depth_to_multiple,
)


def build_roi_features_v2_1(
    grid: torch.Tensor,
    poolers: torch.Tensor,
    mask_grid: torch.Tensor,
    volume: np.ndarray,
    mask_np: np.ndarray,
    dilation_iters: int = 1,
) -> torch.Tensor:
    device = grid.device

    dilated = dilate_mask_grid(mask_grid.to(device).bool(), iters=dilation_iters)

    blocks = []

    # Masked pools — RAW magnitudes (preserves size/extent information)
    blocks.append(mean_pool(grid, dilated))
    blocks.append(max_pool(grid, dilated))
    blocks.append(std_pool(grid, dilated))

    # Context ring — RAW (around original non-dilated mask)
    blocks.append(
        context_ring_pool(grid, mask_grid.to(device).bool(), dilation_iters=2)
    )

    # Multi-scale CPAM — L2 normed per scale (different scales have different magnitudes)
    mask_np_grid = dilated.cpu().numpy()
    if mask_np_grid.any():
        com = center_of_mass(mask_np_grid)
        center = (int(round(com[0])), int(round(com[1])), int(round(com[2])))
    else:
        center = (grid.shape[0] // 2, grid.shape[1] // 2, grid.shape[2] // 2)

    cpam = multiscale_at_center(grid, center)
    cpam_split = cpam.view(len(SCALES), EMBED_DIM)
    blocks.append(torch.cat([l2norm(cpam_split[i]) for i in range(len(SCALES))]))

    # Global context — RAW (magnitude relative to masked pool encodes extent)
    blocks.append(mean_pool(grid))

    # Pooler output triple — L2 normed (different magnitude scale from patch features)
    pool_feats = pooler_aggregate(poolers)
    blocks.append(l2norm(pool_feats["mean"]))
    blocks.append(l2norm(pool_feats["max"]))
    blocks.append(l2norm(pool_feats["std"]))

    # HU statistics — raw
    blocks.append(hu_statistics(volume, mask_np).to(device))

    return torch.cat(blocks)


def build_global_features_v2_1(
    grid: torch.Tensor,
    poolers: torch.Tensor,
    volume: np.ndarray,
) -> torch.Tensor:
    device = grid.device
    blocks = []

    # Global pools — RAW magnitudes
    blocks.append(mean_pool(grid))
    blocks.append(max_pool(grid))
    blocks.append(std_pool(grid))

    # Depth-binned — RAW (magnitude per depth bin encodes tissue density variation)
    depth_feat = depth_binned_pool(grid)
    blocks.append(depth_feat)

    # Top-K — RAW
    blocks.append(topk_pool(grid))

    # Pooler output triple — L2 normed
    pool_feats = pooler_aggregate(poolers)
    blocks.append(l2norm(pool_feats["mean"]))
    blocks.append(l2norm(pool_feats["max"]))
    blocks.append(l2norm(pool_feats["std"]))

    # HU stats — raw
    blocks.append(hu_statistics(volume).to(device))

    return torch.cat(blocks)


@torch.no_grad()
def extract_dense_grid_v2(
    model,
    volume: np.ndarray,
    device: torch.device,
    target_xy: int = 224,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run TAP-CT sliding-window extraction over the full volume.

    Returns:
        grid:    (grid_d, grid_h, grid_w, 768) patch embeddings
        poolers: (n_windows, 768) pooler_output per sliding window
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
    pooler_list: list[torch.Tensor] = []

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

        pooler_list.append(output.pooler_output[0].detach())

    feat_cnt = feat_cnt.clamp(min=1)
    return feat_sum / feat_cnt, torch.stack(pooler_list, dim=0)


def downsample_mask_to_grid_fast(
    mask: np.ndarray, grid_shape: tuple[int, int, int]
) -> torch.Tensor:
    """Fast mask downsampling via strided max-pool."""
    mask_t = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    pd, ph, pw = PATCH_SIZE
    pooled = F.max_pool3d(mask_t, kernel_size=(pd, ph, pw), stride=(pd, ph, pw))
    pooled = pooled.squeeze()
    # Crop or pad to exact grid shape
    gd, gh, gw = grid_shape
    result = torch.zeros(gd, gh, gw)
    sd = min(gd, pooled.shape[0])
    sh = min(gh, pooled.shape[1])
    sw = min(gw, pooled.shape[2])
    result[:sd, :sh, :sw] = pooled[:sd, :sh, :sw]
    return result > 0


def load_mask(path: str | Path, volume_shape: tuple) -> np.ndarray | None:
    """Load a foreground mask and align to volume shape.

    The mask may have a different spacing/size than the image (both are in the
    same physical space, but the mask is typically at the same grid).  We load
    via SimpleITK to handle potential resampling, then convert to LPS (D,H,W).
    """
    if not os.path.exists(path):
        return None
    try:
        import nibabel as nib

        img = nib.load(str(path))
        ras_img = nib.as_closest_canonical(img)
        arr = np.asarray(ras_img.get_fdata(), dtype=np.float32)
        # RAS -> LPS: flip X and Y, then reorder to (Z, Y, X)
        arr = arr[::-1, ::-1, :]
        arr = np.transpose(arr, (2, 1, 0))
        mask = (arr > 0).astype(np.uint8)
        return mask
    except Exception as e:
        print(f"  Warning: failed to load mask {path}: {e}")
        return None


def load_volume(path: str | Path) -> np.ndarray:
    """Load a NIfTI volume and return raw HU values in LPS (D, H, W)."""
    return load_nifti_to_lps_dhw(path)


def load_model(device: torch.device):
    """Load TAP-CT model."""
    from transformers import AutoModel

    model = AutoModel.from_pretrained(
        "fomofo/tap-ct-b-3d", trust_remote_code=True, local_files_only=True
    )
    model = model.to(device).eval()
    return model


def load_vla_head(ckpt_path: str, device, hidden_dim: int = 384, label: str = "VLA"):
    head = VLAHead(in_channels=768, hidden=hidden_dim, out_dim=1080)
    ckpt = torch.load(ckpt_path, weights_only=True, map_location="cpu")
    head.load_state_dict(ckpt["model_state"])
    head = head.to(device).eval()
    print(
        f"Loaded {label}: epoch {ckpt['epoch']}, cos_sim {ckpt.get('cos_sim', 'n/a')}"
    )
    return head


@torch.no_grad()
def compute_global_vla(head, grid: torch.Tensor) -> torch.Tensor:
    """Single forward on full grid → 1080-dim (matches v4 behavior)."""
    x = grid.permute(3, 0, 1, 2).unsqueeze(0)
    return head(x)[0]


def process_scan(
    model,
    global_head,
    per_crop_head,
    image_path,
    mask_path,
    device,
    target_xy=TARGET_XY,
    dilation_iters=1,
):
    volume = load_volume(image_path)
    grid, poolers = extract_dense_grid_v2(model, volume, device, target_xy=target_xy)
    gd, gh, gw = grid.shape[:3]

    native_spacing, native_shape = read_native_spacing(image_path)
    tile_size = grid_tile_sizes((gd, gh, gw), native_spacing, native_shape)

    # v2.1 features (mask-guided or global) + VLA mask_center if present
    vla_center = None
    if mask_path is not None:
        mask_np = load_mask(mask_path, volume.shape)
        if mask_np is not None and mask_np.any():
            mask_resized = (
                F.interpolate(
                    torch.from_numpy(mask_np.astype(np.float32))
                    .unsqueeze(0)
                    .unsqueeze(0),
                    size=(grid.shape[0] * PATCH_SIZE[0], target_xy, target_xy),
                    mode="nearest",
                )
                .squeeze()
                .numpy()
                > 0
            )
            mask_grid = downsample_mask_to_grid_fast(
                mask_resized.astype(np.uint8),
                (gd, gh, gw),
            )
            v2_1_feat = build_roi_features_v2_1(
                grid,
                poolers,
                mask_grid,
                volume,
                mask_np,
                dilation_iters=dilation_iters,
            )
            vla_center = mask_center_grid(mask_grid) or (gd / 2.0, gh / 2.0, gw / 2.0)
        else:
            whole_grid = torch.ones((gd, gh, gw), dtype=torch.bool)
            whole_np = np.ones_like(volume, dtype=np.uint8)
            v2_1_feat = build_roi_features_v2_1(
                grid,
                poolers,
                whole_grid,
                volume,
                whole_np,
                dilation_iters=0,
            )
            vla_center = (gd / 2.0, gh / 2.0, gw / 2.0)
    else:
        v2_1_feat = build_global_features_v2_1(grid, poolers, volume)

    global_vla = compute_global_vla(global_head, grid)  # (1080,)
    per_crop_vla = vla_per_crop_aggregate(
        per_crop_head, grid, tile_size, mask_center=vla_center
    )
    # per_crop_vla: (1080,) for ROI, (2160,) for non-ROI

    return (
        torch.cat([v2_1_feat, global_vla, per_crop_vla]),
        tile_size,
        per_crop_vla.shape[0],
    )


def main():
    parser = argparse.ArgumentParser(
        description="TAP-CT v6 = v2.1 + global VLA + per-crop VLA"
    )
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--global-vla-checkpoint",
        required=True,
        help="v4 v2 head (trained on SPECTRE combiner_cls)",
    )
    parser.add_argument(
        "--per-crop-vla-checkpoint",
        required=True,
        help="v5 head (trained on SPECTRE backbone_cls per crop)",
    )
    parser.add_argument("--masks-dir", default=None)
    parser.add_argument("--target-xy", type=int, default=TARGET_XY)
    parser.add_argument("--dilation-iters", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--scan-list", default=None)
    parser.add_argument("--num-parts", type=int, default=1)
    parser.add_argument("--part-id", type=int, default=0)
    parser.add_argument("--global-vla-dim", type=int, default=384)
    parser.add_argument("--per-crop-vla-dim", type=int, default=1024)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    input_dir = Path(args.input_dir)
    if args.scan_list:
        with open(args.scan_list) as f:
            scans = [input_dir / line.strip() for line in f if line.strip()]
    else:
        scans = sorted(input_dir.glob("*.nii.gz"))
    if args.num_parts > 1:
        scans = [s for i, s in enumerate(scans) if i % args.num_parts == args.part_id]
    print(f"Device: {device}, Processing {len(scans)} scans")

    print("Loading TAP-CT backbone...")
    model = load_model(device)
    print("Loading global VLA head...")
    global_head = load_vla_head(
        args.global_vla_checkpoint, device, args.global_vla_dim, "global VLA"
    )
    print("Loading per-crop VLA head...")
    per_crop_head = load_vla_head(
        args.per_crop_vla_checkpoint, device, args.per_crop_vla_dim, "per-crop VLA"
    )
    print("Ready.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = Path(args.masks_dir) if args.masks_dir else None

    for i, scan_path in enumerate(scans):
        stem = scan_path.name.replace(".nii.gz", "")
        out_path = output_dir / f"{stem}.h5"
        if out_path.exists():
            continue
        t0 = time.time()
        mask_path = None
        if masks_dir:
            cand = masks_dir / scan_path.name
            if cand.exists():
                mask_path = cand
        try:
            feat, tile_size, pc_dim = process_scan(
                model,
                global_head,
                per_crop_head,
                scan_path,
                mask_path,
                device,
                target_xy=args.target_xy,
                dilation_iters=args.dilation_iters,
            )
            feat_np = feat.cpu().numpy()
            with h5py.File(str(out_path), "w") as hf:
                hf.create_dataset("y_hat", data=feat_np)
            print(
                f"[{i + 1}/{len(scans)}] {stem}: dim={feat_np.shape[0]}, "
                f"tile={tile_size}, pc_dim={pc_dim}, time={time.time() - t0:.1f}s"
            )
        except Exception as e:
            print(f"  ERROR on {stem}: {e}")
            import traceback

            traceback.print_exc()

    print("Done.")


if __name__ == "__main__":
    main()
