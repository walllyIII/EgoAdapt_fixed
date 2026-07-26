"""
utils/distributed.py
Minimal DistributedDataParallel (DDP) helpers for multi-GPU / multi-node training
launched via `torchrun`.

Single-process execution (i.e. NOT launched by torchrun) is fully supported: every
helper degrades to a no-op so the exact same code runs unchanged on 1 GPU or CPU.

torchrun sets the env vars we read here: WORLD_SIZE, RANK, LOCAL_RANK.
"""
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def _env_int(name: str, default: int = 0) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def init_distributed() -> dict:
    """Initialise the process group from torchrun env vars.

    Returns a context dict: {rank, world_size, local_rank, distributed, device}.
    If WORLD_SIZE <= 1 (not launched by torchrun) returns a single-process context
    with distributed=False and device left for the caller to choose from cfg.
    """
    world_size = _env_int("WORLD_SIZE", 1)
    rank       = _env_int("RANK", 0)
    local_rank = _env_int("LOCAL_RANK", 0)

    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, init_method="env://",
                                world_size=world_size, rank=rank)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = f"cuda:{local_rank}"
        else:
            device = "cpu"
        return dict(rank=rank, world_size=world_size, local_rank=local_rank,
                    distributed=True, device=device)

    # Not under torchrun — single process. Device chosen by caller (cfg.train.device).
    return dict(rank=0, world_size=1, local_rank=0, distributed=False, device=None)


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def barrier() -> None:
    """Block until all ranks reach this point (no-op when not distributed)."""
    if is_dist():
        dist.barrier()


def cleanup() -> None:
    if is_dist():
        dist.destroy_process_group()


def unwrap(model):
    """Return the underlying module from a DDP wrapper (or the model unchanged)."""
    return model.module if isinstance(model, DDP) else model


def wrap_ddp(model, local_rank: int, find_unused_parameters: bool = True):
    """Wrap `model` in DDP when running distributed; otherwise return it unchanged.

    Models with no trainable parameters (e.g. a frozen teacher, or phi during
    policy-only stages) are returned unchanged — DDP requires at least one
    parameter that requires grad, and a frozen model needs no gradient sync.

    find_unused_parameters defaults to True because several stages only use a
    subset of a model's heads per step (e.g. phi's noun head is skipped when no
    noun labels are present); DDP would otherwise raise on the un-synced params.
    """
    if not is_dist():
        return model
    if not any(p.requires_grad for p in model.parameters()):
        return model
    if torch.cuda.is_available():
        return DDP(model, device_ids=[local_rank], output_device=local_rank,
                   find_unused_parameters=find_unused_parameters)
    return DDP(model, find_unused_parameters=find_unused_parameters)


def allreduce_grads(model) -> None:
    """Average `model`'s gradients across ranks by hand. No-op when not distributed.

    For modules DDP cannot wrap because their parameters are not reached through their
    own ``forward``. models/adafuse.py's AdaFuseController is the case this exists for:
    its policies are invoked from *inside* FasterNetBlock.forward, so DDP's forward
    hook never fires (and calling a DDP module once per block would be six forwards per
    iteration, which DDP's reducer does not support). Call this after ``loss.backward()``
    and before ``optimizer.step()``.
    """
    if not is_dist():
        return
    world = float(get_world_size())
    for p in model.parameters():
        if p.grad is not None:
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad /= world


def set_epoch(loader, epoch: int) -> None:
    """Call sampler.set_epoch(epoch) so DistributedSampler reshuffles each epoch.

    Safe no-op for loaders without a DistributedSampler.
    """
    sampler = getattr(loader, "sampler", None)
    if sampler is not None and hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)
