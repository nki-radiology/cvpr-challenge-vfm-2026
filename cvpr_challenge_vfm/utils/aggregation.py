import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation

from cvpr_challenge_vfm.utils.constants import (
    EMBED_DIM,
    N_DEPTH_BINS,
    SCALES,
    SUBGRID_SHAPE,
)
from cvpr_challenge_vfm.utils.helpers import extract_spectre_crop_sub_grid, tile_grid


def mean_pool(grid: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean pool over spatial dims, optionally masked. grid: (D,H,W,E)."""
    if mask is not None and mask.any():
        m = mask.unsqueeze(-1)  # (D,H,W,1)
        return (grid * m).sum(dim=(0, 1, 2)) / m.sum().clamp(min=1)
    return grid.mean(dim=(0, 1, 2))


def max_pool(grid: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is not None and mask.any():
        m = mask.unsqueeze(-1)
        masked = grid * m + (~mask).unsqueeze(-1).float() * (-1e9)
        return masked.amax(dim=(0, 1, 2))
    return grid.amax(dim=(0, 1, 2))


def std_pool(grid: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is not None and mask.any():
        m = mask.unsqueeze(-1)
        n = m.sum().clamp(min=2)
        mean = (grid * m).sum(dim=(0, 1, 2)) / n
        var = ((grid - mean) ** 2 * m).sum(dim=(0, 1, 2)) / n
        return var.sqrt()
    return grid.std(dim=(0, 1, 2))


def context_ring_pool(
    grid: torch.Tensor,
    mask: torch.Tensor,
    dilation_iters: int = 2,
) -> torch.Tensor:
    """Mean-pool patches in a dilated ring around the mask (surrounding context)."""
    mask_np = mask.cpu().numpy().astype(bool)
    dilated = binary_dilation(mask_np, iterations=dilation_iters)
    ring = torch.from_numpy(dilated & ~mask_np).to(grid.device).float()
    if ring.sum() < 1:
        return mean_pool(grid)  # fallback to global
    return mean_pool(grid, ring.bool())


def multiscale_at_center(
    grid: torch.Tensor,
    center: tuple[int, int, int],
    scales: list[float] = SCALES,
    base_size: int = 3,
) -> torch.Tensor:
    """CPAM multi-scale descriptors centered on a point. Returns concat of all scales."""
    D, H, W, E = grid.shape
    cd, ch, cw = center
    descs = []
    for s in scales:
        r = max(1, int(base_size * s))
        d0, d1 = max(0, cd - r // 2), min(D, cd + r // 2 + 1)
        h0, h1 = max(0, ch - r // 2), min(H, ch + r // 2 + 1)
        w0, w1 = max(0, cw - r // 2), min(W, cw + r // 2 + 1)
        region = grid[d0:d1, h0:h1, w0:w1]
        if region.numel() == 0:
            descs.append(torch.zeros(E, device=grid.device))
        else:
            descs.append(region.mean(dim=(0, 1, 2)))
    return torch.cat(descs)  # (len(scales) * E,)


def depth_binned_pool(grid: torch.Tensor, n_bins: int = N_DEPTH_BINS) -> torch.Tensor:
    """Split volume into depth bins and mean-pool each."""
    D = grid.shape[0]
    descs = []
    for i in range(n_bins):
        d0 = int(D * i / n_bins)
        d1 = int(D * (i + 1) / n_bins)
        if d1 <= d0:
            d1 = d0 + 1
        descs.append(grid[d0 : min(d1, D)].mean(dim=(0, 1, 2)))
    return torch.cat(descs)  # (n_bins * E,)


def topk_pool(grid: torch.Tensor, k: int = 64) -> torch.Tensor:
    """Select top-K patches by L2 norm, then mean-pool."""
    flat = grid.reshape(-1, EMBED_DIM)  # (N, E)
    norms = flat.norm(dim=1)
    k = min(k, flat.shape[0])
    _, idx = norms.topk(k)
    return flat[idx].mean(dim=0)


def hu_statistics(
    volume: np.ndarray, mask_np: np.ndarray | None = None
) -> torch.Tensor:
    """Compute simple HU intensity statistics within a region."""
    if mask_np is not None and mask_np.any():
        vals = volume[mask_np > 0]
    else:
        vals = volume.ravel()

    if len(vals) == 0:
        return torch.zeros(16)

    stats = [
        np.mean(vals),
        np.std(vals),
        np.median(vals),
        np.percentile(vals, 5),
        np.percentile(vals, 25),
        np.percentile(vals, 75),
        np.percentile(vals, 95),
        np.min(vals),
        np.max(vals),
        np.mean(vals > 300),  # bone fraction
        np.mean(vals < -500),  # air/lung fraction
        np.mean((vals > -100) & (vals < 200)),  # soft tissue fraction
        np.mean((vals > -30) & (vals < 30)),  # fluid/water fraction
        len(vals) / 1e6,  # volume in millions of voxels
        np.mean(vals > 0),  # fraction positive HU
        float(np.mean(np.abs(np.diff(np.sort(vals[:: max(1, len(vals) // 1000)])))))
        if len(vals) > 1
        else 0,  # intensity gradient proxy
    ]
    return torch.tensor(stats, dtype=torch.float32)


def pooler_aggregate(poolers: torch.Tensor) -> dict[str, torch.Tensor]:
    """Aggregate per-window pooler outputs into mean/max/std.

    poolers: (n_windows, 768)
    """
    if poolers.shape[0] == 0:
        z = torch.zeros(
            EMBED_DIM, device=poolers.device if poolers.numel() > 0 else "cpu"
        )
        return {"mean": z, "max": z, "std": z}

    return {
        "mean": poolers.mean(dim=0),
        "max": poolers.amax(dim=0),
        "std": poolers.std(dim=0)
        if poolers.shape[0] > 1
        else torch.zeros_like(poolers[0]),
    }


@torch.no_grad()
def vla_per_crop_aggregate(
    vla_head,
    grid: torch.Tensor,
    tile_size,
    bbox=None,
    mask_center=None,
    batch_size: int = 32,
) -> torch.Tensor:
    """Run VLA head.

    ROI (mask_center given): take a fixed `tile_size` crop (matching SPECTRE's
    128×128×64 mm training footprint) centered on the mask centroid,
    resize to (16,16,16), single forward → 1080-dim.
    Non-ROI (mask_center None): tile full grid, mean+max aggregate → 2160-dim.
    """
    if mask_center is not None:
        sub = extract_spectre_crop_sub_grid(grid, mask_center, tile_size)
        t = sub.permute(3, 0, 1, 2).unsqueeze(0)  # (1, 768, D, H, W)
        t = F.interpolate(t, size=SUBGRID_SHAPE, mode="trilinear", align_corners=False)
        return vla_head(t)[0]  # (1080,)

    subs = tile_grid(grid, tile_size)
    if not subs:
        subs = [grid]

    outs = []
    for i in range(0, len(subs), batch_size):
        chunk = subs[i : i + batch_size]
        resized = []
        for s in chunk:
            t = s.permute(3, 0, 1, 2).unsqueeze(0)
            t = F.interpolate(
                t, size=SUBGRID_SHAPE, mode="trilinear", align_corners=False
            )
            resized.append(t[0])
        batch = torch.stack(resized, dim=0)
        out = vla_head(batch)
        outs.append(out)

    all_out = torch.cat(outs, dim=0)
    return torch.cat([all_out.mean(dim=0), all_out.amax(dim=0)], dim=0)  # (2160,)
