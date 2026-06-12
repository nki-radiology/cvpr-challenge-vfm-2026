import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from cvpr_challenge_vfm.utils.helpers import spectre_crop_to_tapct_grid


class DistillationDataset(Dataset):
    """Pairs TAP-CT patch grids with SPECTRE combiner CLS targets.

    Accepts multiple SPECTRE embedding directories (e.g., per-condition) and
    indexes by scan stem. The teacher CLS is the first 1080 dims of y_hat.
    """

    def __init__(
        self,
        grid_dirs: list[str],
        spectre_dirs: list[str],
        crop_depth_size: int = 48,
        augment: bool = True,
    ):
        self.crop_depth_size = crop_depth_size
        self.augment = augment

        # Index all TAP-CT grids by stem
        grid_lookup = {}
        for gd in grid_dirs:
            for f in Path(gd).glob("*.npz"):
                grid_lookup[f.stem] = str(f)

        # Index all SPECTRE embeddings by stem (prefer first hit if dup)
        spectre_lookup = {}
        for sd in spectre_dirs:
            for f in Path(sd).glob("*.h5"):
                if f.stem not in spectre_lookup:
                    spectre_lookup[f.stem] = str(f)

        # Intersect
        common_stems = sorted(set(grid_lookup.keys()) & set(spectre_lookup.keys()))
        self.pairs = [(grid_lookup[s], spectre_lookup[s]) for s in common_stems]

        if not self.pairs:
            raise ValueError("No matching grid/SPECTRE pairs found")

        print(f"DistillationDataset: {len(self.pairs)} paired scans")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        grid_path, spectre_path = self.pairs[index]

        # Memory-efficient load: mmap the npz, only materialize the depth slice we need
        with np.load(grid_path, mmap_mode="r") as data:
            full_grid = data["grid"]  # mmap'd (D', 28, 28, 768)
            D = full_grid.shape[0]
            # Pick depth slice up front to avoid loading full grid into RAM
            if D >= self.crop_depth_size:
                start = (
                    random.randint(0, D - self.crop_depth_size) if self.augment else 0
                )
                grid_np = np.array(full_grid[start : start + self.crop_depth_size])
            else:
                # Short scan: load all and replicate
                grid_np = np.array(full_grid)
                n_repeats = (self.crop_depth_size + D - 1) // D
                grid_np = np.tile(grid_np, (n_repeats, 1, 1, 1))[: self.crop_depth_size]

        grid = torch.from_numpy(grid_np)  # (crop_d, 28, 28, 768)
        grid = grid.permute(3, 0, 1, 2).contiguous()  # (768, crop_d, 28, 28)

        # Apply non-spatial augmentations (flip + dropout + noise)
        if self.augment:
            if random.random() > 0.5:
                grid = grid.flip(dims=[3])  # L-R flip
            if random.random() > 0.7:
                grid = grid.flip(dims=[2])  # A-P flip
            drop_rate = random.uniform(0.05, 0.15)
            mask = (
                torch.rand(1, grid.shape[1], grid.shape[2], grid.shape[3]) > drop_rate
            )
            grid = grid * mask.float()
            noise_std = random.uniform(0.05, 0.1)
            grid = grid + torch.randn_like(grid) * noise_std

        cls_target = torch.tensor(
            np.load(spectre_path)["combiner_cls"], dtype=torch.float32
        )

        return grid, cls_target


class PerCropDistillDataset(Dataset):
    """Serves (sub_grid, teacher_cls) pairs drawn from random scans.

    Each __getitem__:
      1. Pick a random scan
      2. Pick a random crop from its N_crops
      3. Load TAP-CT grid, extract sub-grid for that crop
      4. Pad/resize sub-grid to fixed shape for batching
      5. Return (sub_grid, teacher_cls)
    """

    def __init__(
        self,
        grid_dirs: list[str],
        target_dirs: list[str],
        min_patches_per_dim: int = 2,
        pad_to=(16, 16, 16),  # (Dk, Hk, Wk) — fixed sub-grid size for batching
    ):
        self.pad_to = pad_to
        self.min_patches = min_patches_per_dim

        # Index grids by stem — prefer .npy (true mmap) over .npz
        grid_lookup = {}
        for gd in grid_dirs:
            for f in Path(gd).glob("*.npy"):
                grid_lookup[f.stem] = str(f)
            # Fallback: include any .npz files that haven't been converted
            for f in Path(gd).glob("*.npz"):
                if f.stem not in grid_lookup:
                    grid_lookup[f.stem] = str(f)

        # Index per-crop targets by stem
        self.pairs = []
        for td in target_dirs:
            for f in Path(td).glob("*.npz"):
                if f.stem in grid_lookup:
                    self.pairs.append((grid_lookup[f.stem], str(f)))

        if not self.pairs:
            raise ValueError("No matched grid/target pairs")
        print(f"PerCropDistillDataset: {len(self.pairs)} paired scans")

    def __len__(self):
        # Virtual length: 10 random crops per scan per epoch
        return len(self.pairs) * 10

    def __getitem__(self, index):
        scan_idx = index // 10
        grid_path, target_path = self.pairs[scan_idx]

        # Load targets (small file, full load is fine)
        td = np.load(target_path)
        backbone_cls = td["backbone_cls"]  # (N, 1080)
        crop_positions = td["crop_positions"]  # (N, 3) (x, y, z) in RAS at 1×1×2mm
        native_shape = td["native_shape"]  # (X, Y, Z)
        native_spacing = td["native_spacing"]  # (sx, sy, sz)

        n_crops = backbone_cls.shape[0]

        # Retry picking a crop with enough TAP-CT overlap (some crops may have near-zero size after mapping)
        for _ in range(5):
            crop_idx = random.randint(0, n_crops - 1)

            # Memory-mapped grid load (true mmap on .npy, falls back to full-read on .npz)
            if grid_path.endswith(".npy"):
                grid = np.load(grid_path, mmap_mode="r")  # real memory map
            else:
                with np.load(grid_path, mmap_mode="r") as d:
                    grid = d["grid"]  # .npz — full read
            grid_shape = grid.shape[:3]
            gz0, gz1, gy0, gy1, gx0, gx1 = spectre_crop_to_tapct_grid(
                crop_positions[crop_idx],
                native_shape,
                native_spacing,
                grid_shape,
            )
            dk = gz1 - gz0
            hk = gy1 - gy0
            wk = gx1 - gx0

            if dk < self.min_patches or hk < self.min_patches or wk < self.min_patches:
                continue

            # Materialize sub-grid (tiny region, fast with real mmap)
            sub = np.array(grid[gz0:gz1, gy0:gy1, gx0:gx1])
            break
        else:
            # No valid crop after 5 retries — fall back to full grid
            if grid_path.endswith(".npy"):
                sub = np.array(np.load(grid_path, mmap_mode="r"))
            else:
                with np.load(grid_path) as d:
                    sub = np.array(d["grid"])
            crop_idx = 0  # arbitrary target

        target_cls = backbone_cls[crop_idx]  # (1080,)

        # Resize sub-grid to fixed shape for batching (trilinear interp)
        sub_t = (
            torch.from_numpy(sub).permute(3, 0, 1, 2).unsqueeze(0)
        )  # (1, 768, dk, hk, wk)
        sub_resized = F.interpolate(
            sub_t, size=self.pad_to, mode="trilinear", align_corners=False
        )
        sub_final = sub_resized[0]  # (768, Dk, Hk, Wk)

        return sub_final, torch.from_numpy(target_cls).float()
