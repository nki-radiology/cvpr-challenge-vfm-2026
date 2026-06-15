import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation

from cvpr_challenge_vfm.utils.constants import (
    SPECTRE_MM_XY,
    SPECTRE_MM_Z,
    TARGET_XY,
)


def l2norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """L2-normalize a feature block. Preserves zero vectors."""
    n = x.norm(p=2) + eps
    return x / n


def dilate_mask_grid(
    mask_grid: torch.Tensor,
    iters: int = 1,
) -> torch.Tensor:
    """Dilate a boolean patch-grid mask by `iters` 3D iterations.

    For small lesions (3-5mm) the downsampled patch mask may have only 1-2
    foreground cells. Dilating by 1 iteration (≈ one patch in every direction)
    roughly doubles the receptive area without losing specificity.
    """
    if not mask_grid.any() or iters <= 0:
        return mask_grid
    dilated_np = binary_dilation(mask_grid.cpu().numpy(), iterations=iters)
    return torch.from_numpy(dilated_np).to(mask_grid.device)


def read_native_spacing(path) -> tuple:
    """Return RAS native spacing (sx, sy, sz) and shape (X, Y, Z)."""
    img = nib.as_closest_canonical(nib.load(str(path)))
    sx, sy, sz = (float(s) for s in img.header.get_zooms()[:3])
    X, Y, Z = img.shape[:3]
    return (sx, sy, sz), (X, Y, Z)


def grid_tile_sizes(grid_shape, native_spacing, native_shape):
    """Compute SPECTRE-equivalent tile sizes in TAP-CT grid space.

    grid_shape:     (Dg, Hg, Wg) — Z, Y, X patches in LPS
    native_spacing: (sx, sy, sz) mm (RAS)
    native_shape:   (X, Y, Z) RAS voxels
    Returns (dz, dy, dx) tile size (each ≥ 2).
    """
    sx, sy, sz = native_spacing
    X, Y, Z = native_shape
    # Physical span of the scan in mm
    x_phys = X * sx
    y_phys = Y * sy
    # TAP-CT patch = 8 voxels of 224-resized XY
    #   → one patch covers 8/224 * x_phys mm in X
    mm_per_x_patch = 8.0 * x_phys / TARGET_XY
    mm_per_y_patch = 8.0 * y_phys / TARGET_XY
    # TAP-CT Z patch = 4 native slices → mm_per_z_patch = 4 * sz
    mm_per_z_patch = 4.0 * sz

    dx = max(2, int(round(SPECTRE_MM_XY / max(mm_per_x_patch, 1e-3))))
    dy = max(2, int(round(SPECTRE_MM_XY / max(mm_per_y_patch, 1e-3))))
    dz = max(2, int(round(SPECTRE_MM_Z / max(mm_per_z_patch, 1e-3))))

    Dg, Hg, Wg = grid_shape
    dz = min(dz, Dg)
    dy = min(dy, Hg)
    dx = min(dx, Wg)
    return dz, dy, dx


def mask_center_grid(mask_grid: torch.Tensor | np.ndarray):
    """Return the (z, y, x) center-of-mass of a boolean grid, or None if empty."""
    if isinstance(mask_grid, torch.Tensor):
        mask_grid = mask_grid.cpu().numpy()
    idx = np.where(mask_grid > 0)
    if len(idx[0]) == 0:
        return None
    return (float(idx[0].mean()), float(idx[1].mean()), float(idx[2].mean()))


def tile_grid(grid: torch.Tensor, tile_size, bbox=None):
    """Non-overlapping tiling with trailing partial tiles clipped to end.

    grid: (Dg, Hg, Wg, 768) on device.
    bbox: optional (z0, z1, y0, y1, x0, x1) — restrict tiling to this region.
    Returns list of sub-grids (each Dg_i, Hg_i, Wg_i, 768).
    """
    dz, dy, dx = tile_size
    Dg, Hg, Wg, C = grid.shape
    if bbox is None:
        z_s, z_e, y_s, y_e, x_s, x_e = 0, Dg, 0, Hg, 0, Wg
    else:
        z_s, z_e, y_s, y_e, x_s, x_e = bbox
    subs = []
    for z0 in range(z_s, z_e, dz):
        for y0 in range(y_s, y_e, dy):
            for x0 in range(x_s, x_e, dx):
                z1 = min(z0 + dz, z_e)
                y1 = min(y0 + dy, y_e)
                x1 = min(x0 + dx, x_e)
                # Skip tiles smaller than 2 in any dim (cannot trilinear-resize meaningfully)
                if (z1 - z0) < 2 or (y1 - y0) < 2 or (x1 - x0) < 2:
                    continue
                subs.append(grid[z0:z1, y0:y1, x0:x1])
    return subs


def extract_spectre_crop_sub_grid(grid: torch.Tensor, center, tile_size):
    """Extract a sub-grid of shape `tile_size` centered on `center` grid coords.

    If the requested crop extends beyond the grid boundaries, zero-pad to keep
    the fixed shape (matches training distribution of SPECTRE 128×128×64 mm crops).
    Returns (dz, dy, dx, 768) tensor on the same device as `grid`.
    """
    Dg, Hg, Wg, C = grid.shape
    dz, dy, dx = tile_size
    cz, cy, cx = center
    # Desired start indices (can be negative)
    z0 = int(round(cz - dz / 2))
    y0 = int(round(cy - dy / 2))
    x0 = int(round(cx - dx / 2))
    z1, y1, x1 = z0 + dz, y0 + dy, x0 + dx

    # Clamp to grid and track pad amounts
    zs, ys, xs = max(0, z0), max(0, y0), max(0, x0)
    ze, ye, xe = min(Dg, z1), min(Hg, y1), min(Wg, x1)
    sub = grid[zs:ze, ys:ye, xs:xe]

    pad_z0, pad_y0, pad_x0 = zs - z0, ys - y0, xs - x0
    pad_z1, pad_y1, pad_x1 = z1 - ze, y1 - ye, x1 - xe
    if any([pad_z0, pad_y0, pad_x0, pad_z1, pad_y1, pad_x1]):
        # F.pad uses (last-dim first): (C_l, C_r, W_l, W_r, H_l, H_r, D_l, D_r)
        # Our tensor is (D, H, W, C): channels last.
        sub = F.pad(sub, (0, 0, pad_x0, pad_x1, pad_y0, pad_y1, pad_z0, pad_z1))
    return sub


def map_spectre_crop_to_grid(
    crop_xyz: np.ndarray,  # (3,) int — (x0, y0, z0) in resampled RAS voxels
    resampled_shape: np.ndarray,  # (3,) (X_rs, Y_rs, Z_rs) at SPECTRE (1,1,2) mm
    grid_shape: tuple,  # (grid_d, grid_h, grid_w)
    crop_size: tuple = (128, 128, 64),  # SPECTRE crop voxels in (x, y, z)
):
    """Return (d_start, d_end, h_start, h_end, w_start, w_end) integer ranges
    indexing into the TAP-CT grid (LPS-DHW). Ranges are half-open."""
    x0, y0, z0 = int(crop_xyz[0]), int(crop_xyz[1]), int(crop_xyz[2])
    cx, cy, cz = crop_size
    X_rs, Y_rs, Z_rs = (
        int(resampled_shape[0]),
        int(resampled_shape[1]),
        int(resampled_shape[2]),
    )
    gd, gh, gw = grid_shape

    # Fractional bbox in RAS span
    fx_lo, fx_hi = x0 / max(1, X_rs), (x0 + cx) / max(1, X_rs)
    fy_lo, fy_hi = y0 / max(1, Y_rs), (y0 + cy) / max(1, Y_rs)
    fz_lo, fz_hi = z0 / max(1, Z_rs), (z0 + cz) / max(1, Z_rs)

    fx_lo, fx_hi = max(0.0, min(1.0, fx_lo)), max(0.0, min(1.0, fx_hi))
    fy_lo, fy_hi = max(0.0, min(1.0, fy_lo)), max(0.0, min(1.0, fy_hi))
    fz_lo, fz_hi = max(0.0, min(1.0, fz_lo)), max(0.0, min(1.0, fz_hi))

    # RAS Z → LPS D (same direction in TAP-CT loader)
    d_start = int(np.floor(fz_lo * gd))
    d_end = int(np.ceil(fz_hi * gd))
    # RAS Y → LPS H is flipped
    h_start = int(np.floor((1.0 - fy_hi) * gh))
    h_end = int(np.ceil((1.0 - fy_lo) * gh))
    # RAS X → LPS W is flipped
    w_start = int(np.floor((1.0 - fx_hi) * gw))
    w_end = int(np.ceil((1.0 - fx_lo) * gw))

    # Guarantee at least one voxel
    d_start = max(0, min(gd - 1, d_start))
    d_end = max(d_start + 1, min(gd, d_end))
    h_start = max(0, min(gh - 1, h_start))
    h_end = max(h_start + 1, min(gh, h_end))
    w_start = max(0, min(gw - 1, w_start))
    w_end = max(w_start + 1, min(gw, w_end))
    return d_start, d_end, h_start, h_end, w_start, w_end


def pad_or_trilerp(sub: torch.Tensor, target: tuple) -> torch.Tensor:
    """Bring sub (C, d, h, w) to (C, td, th, tw) via trilinear interpolation."""
    td, th, tw = target
    sub = sub.unsqueeze(0)  # (1, C, d, h, w)
    out = F.interpolate(sub, size=(td, th, tw), mode="trilinear", align_corners=False)
    return out.squeeze(0)
