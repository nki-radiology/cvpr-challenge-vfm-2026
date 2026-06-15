import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from cvpr_challenge_vfm.utils.helpers import (
    map_spectre_crop_to_grid,
    pad_or_trilerp,
)


class DistillationDataset(Dataset):
    """Pairs TAP-CT patch grids with SPECTRE combiner CLS targets.

    Accepts multiple SPECTRE embedding directories (e.g., per-condition) and
    indexes by scan stem.
    """

    def __init__(
        self,
        grid_dirs: list[str],
        spectre_dirs: list[str],
        crop_depth_size: int = 48,
        augment: bool = True,
        stem_filter: set[str] | None = None,
    ):
        self.crop_depth_size = crop_depth_size
        self.augment = augment

        # Index all TAP-CT grids by stem
        grid_lookup = {}
        for gd in grid_dirs:
            for f in Path(gd).glob("*.npz"):
                if stem_filter is None or f.stem in stem_filter:
                    grid_lookup[f.stem] = str(f)

        # Index all SPECTRE embeddings by stem (prefer first hit if dup)
        spectre_lookup = {}
        for sd in spectre_dirs:
            for f in Path(sd).glob("*.npz"):
                if stem_filter is not None and f.stem not in stem_filter:
                    continue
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
    """Pair TAP-CT grids with SPECTRE per-crop backbone CLS, one sample = one crop."""

    def __init__(
        self,
        grid_dirs: list[str],
        target_dirs: list[str],
        pad_d: int = 16,
        pad_h: int = 16,
        pad_w: int = 16,
        stem_filter: set[str] | None = None,
        crops_per_scan: int = 5,
    ):
        """
        crops_per_scan: samples drawn per scan per epoch. __len__ = n_scans * crops_per_scan.
        Each __getitem__ picks scan = idx // crops_per_scan and a random crop_idx from that
        scan's SPECTRE npz. This matches the original training pattern (~1919 batches * 32
        on 12k scans => ~5 samples/scan/epoch).
        """
        self.pad = (pad_d, pad_h, pad_w)
        self.crops_per_scan = crops_per_scan

        # stem -> grid path (npz)
        grid_map = {}
        for gd in grid_dirs:
            for p in Path(gd).glob("*.npz"):
                if stem_filter is None or p.stem in stem_filter:
                    grid_map.setdefault(p.stem, p)

        # stem -> target path (npz with backbone_cls + crop_positions + metadata)
        target_map = {}
        for td in target_dirs:
            for p in Path(td).glob("*.npz"):
                if stem_filter is None or p.stem in stem_filter:
                    target_map.setdefault(p.stem, p)

        common = sorted(set(grid_map) & set(target_map))
        if not common:
            raise RuntimeError("No matching grid/target pairs found")

        # stem -> (grid_path, target_path, n_crops)
        self.scans = []
        for stem in common:
            with np.load(target_map[stem]) as d:
                n_crops = int(d["backbone_cls"].shape[0])
            self.scans.append((stem, grid_map[stem], target_map[stem], n_crops))
        print(
            f"PerCropDistillDataset: {len(self.scans)} paired scans "
            f"(len={len(self.scans) * self.crops_per_scan} at crops_per_scan={self.crops_per_scan})",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.scans) * self.crops_per_scan

    def __getitem__(self, index: int):
        scan_idx = index % len(self.scans)
        stem, grid_path, target_path, n_crops = self.scans[scan_idx]
        crop_i = random.randrange(n_crops)
        try:
            with np.load(target_path) as td:
                backbone_cls = td["backbone_cls"][crop_i]  # (1080,)
                crop_pos = td["crop_positions"][
                    crop_i
                ]  # (3,) xyz in resampled RAS voxels
                resampled_shape = td["resampled_shape"]  # (3,) X,Y,Z
        except Exception:
            return self.__getitem__((index + 1) % len(self))

        try:
            with np.load(grid_path) as gd:
                grid_np = gd["grid"]  # (D, H, W, 768) fp16 or fp32
        except Exception:
            return self.__getitem__((index + 1) % len(self))

        gd_, gh_, gw_ = grid_np.shape[:3]
        d0, d1, h0, h1, w0, w1 = map_spectre_crop_to_grid(
            crop_pos, resampled_shape, (gd_, gh_, gw_)
        )
        sub = grid_np[d0:d1, h0:h1, w0:w1, :]  # (d, h, w, 768)
        sub = torch.from_numpy(np.ascontiguousarray(sub)).float()
        sub = sub.permute(3, 0, 1, 2).contiguous()  # (768, d, h, w)

        sub = pad_or_trilerp(sub, self.pad)  # (768, pad_d, pad_h, pad_w)
        target = torch.from_numpy(np.ascontiguousarray(backbone_cls)).float()
        return sub, target
