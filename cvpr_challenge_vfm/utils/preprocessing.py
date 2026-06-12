"""Preprocessing utilities for TAP-CT volumes."""

from pathlib import Path
from typing import Optional, Sequence

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from cvpr_challenge_vfm.utils.constants import DEFAULT_CLIP, DEFAULT_MEAN, DEFAULT_STD


def load_nifti_to_lps_dhw(path: str | Path) -> np.ndarray:
    """
    Load a NIfTI file and return data in LPS orientation as (depth, height, width).

    nibabel loads data as (X, Y, Z). We first canonicalize to RAS, then flip
    X and Y to obtain LPS, and finally reorder axes to (Z, Y, X) so the first
    dimension corresponds to axial depth.
    """
    img = nib.load(str(path))
    ras_img = nib.as_closest_canonical(img)
    ras_data = np.asarray(ras_img.get_fdata(), dtype=np.float32)
    lps_data = ras_data[::-1, ::-1, :]  # flip X and Y to move from RAS to LPS
    dhw = np.transpose(lps_data, (2, 1, 0))
    return dhw


def resize_volume(
    volume: np.ndarray,
    target_xy: int = 224,
    target_depth: Optional[int] = None,
) -> torch.Tensor:
    """Resize a (D, H, W) volume to (target_depth, target_xy, target_xy)."""
    vol = np.asarray(volume, dtype=np.float32)
    depth = vol.shape[0] if target_depth is None else int(target_depth)
    tensor = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)  # (1, 1, D, H, W)
    resized = F.interpolate(
        tensor,
        size=(depth, target_xy, target_xy),
        mode="trilinear",
        align_corners=False,
    )
    return resized


def pad_depth_to_multiple(tensor: torch.Tensor, multiple: int = 4) -> torch.Tensor:
    """Zero-pad depth so it is divisible by `multiple`."""
    depth = tensor.shape[2]
    remainder = depth % multiple
    if remainder == 0:
        return tensor
    pad_depth = multiple - remainder
    # F.pad uses (W_left, W_right, H_left, H_right, D_left, D_right)
    return F.pad(tensor, (0, 0, 0, 0, 0, pad_depth))


def preprocess_volume(
    volume: np.ndarray,
    target_xy: int = 224,
    target_depth: Optional[int] = None,
    clip_values: Sequence[float] = DEFAULT_CLIP,
    mean: float = DEFAULT_MEAN,
    std: float = DEFAULT_STD,
) -> torch.Tensor:
    """
    Apply the TAP-CT preprocessing steps to a volume.

    Steps:
      1. Resize to (target_depth or original depth, target_xy, target_xy).
      2. Pad depth to be divisible by 4.
      3. Clip HU values.
      4. Z-score normalize.

    Returns a tensor of shape (1, depth, target_xy, target_xy) ready for batching.
    """
    vol = np.asarray(volume, dtype=np.float32)
    vol = np.clip(vol, clip_values[0], clip_values[1])

    resized = resize_volume(vol, target_xy=target_xy, target_depth=target_depth)
    padded = pad_depth_to_multiple(resized, multiple=4)

    # Normalize
    normalized = (padded - mean) / std
    return normalized.squeeze(0)  # -> (1, D, H, W)


__all__ = [
    "DEFAULT_CLIP",
    "DEFAULT_MEAN",
    "DEFAULT_STD",
    "load_nifti_to_lps_dhw",
    "pad_depth_to_multiple",
    "preprocess_volume",
    "resize_volume",
]
