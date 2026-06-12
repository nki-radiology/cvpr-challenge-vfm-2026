import torch
import torch.nn as nn


class VLAHead(nn.Module):
    """3D CNN on TAP-CT patch grid → (out_dim,) distilled against SPECTRE CLS."""

    def __init__(self, in_channels: int = 768, hidden: int = 768, out_dim: int = 1080):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, hidden, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(32, hidden),
            nn.GELU(),
            nn.Conv3d(hidden, hidden, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(32, hidden),
            nn.GELU(),
            nn.Conv3d(hidden, hidden, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(32, hidden),
            nn.GELU(),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, in_channels, D, H, W) → (B, out_dim)"""
        feats = self.encoder(x)
        return self.head(feats)
