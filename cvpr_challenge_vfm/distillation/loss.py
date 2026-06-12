import torch
import torch.nn.functional as F


def cosine_distill_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - cosine_similarity (minimize → direction matches)."""
    pred_n = F.normalize(pred, dim=-1)
    target_n = F.normalize(target, dim=-1)
    return (1.0 - (pred_n * target_n).sum(dim=-1)).mean()
