import os

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP


def ddp_world():
    """Return (world_size, rank, local_rank). All 1/0/0 if not under torchrun."""
    ws = int(os.environ.get("WORLD_SIZE", "1"))
    rk = int(os.environ.get("RANK", "0"))
    lr = int(os.environ.get("LOCAL_RANK", "0"))
    return ws, rk, lr


def is_main(rank: int) -> bool:
    return rank == 0


def ddp_setup(rank: int, local_rank: int):
    """Initialize the NCCL process group. torchrun must have set MASTER_ADDR/PORT."""
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)


def ddp_cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()


def all_reduce_mean(t: torch.Tensor) -> torch.Tensor:
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    t = t / dist.get_world_size()
    return t


def model_to_save(model: nn.Module | DDP):
    return model.module if isinstance(model, DDP) else model
