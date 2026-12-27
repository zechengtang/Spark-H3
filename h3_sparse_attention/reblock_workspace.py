"""FP32 matrix products for the Diffusers and ComfyUI Reblock planners."""
from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import get_ident

import torch


# The owner is the current controller's existing, resettable plan cache.
# Standalone math calls have no owner and never share writable results.
_active_cache = ContextVar("reblock_fp32_cache", default=None)


@contextmanager
def reblock_workspace(controller):
    """Use this controller's scratch space only for the current call."""
    token = _active_cache.set(controller.rope_sol_key_clustering_static)
    try:
        yield
    finally:
        _active_cache.reset(token)


def with_reblock_workspace(build):
    """Bind a planner to the workspace of its first argument."""
    @wraps(build)
    def run(controller, *args, **kwargs):
        with reblock_workspace(controller):
            return build(controller, *args, **kwargs)

    return run


def fp32_scratch(like: torch.Tensor, shape: tuple[int, ...], slot: str) -> torch.Tensor:
    """Borrow a contiguous output until the next use of this slot."""
    cache = _active_cache.get()
    device = like.device
    if cache is None:
        return torch.empty(shape, device=device, dtype=torch.float32)

    stream = None
    if like.is_cuda:
        # Captured outputs must live in the graph's own pool. Never bind an
        # eager allocation whose address could change on a later resize.
        if device.index != torch.cuda.current_device() or torch.cuda.is_current_stream_capturing():
            return torch.empty(shape, device=device, dtype=torch.float32)
        stream = torch.cuda.current_stream(device).cuda_stream

    # Keep one capacity per slot. Switching devices, streams or threads
    # replaces the allocation rather than retaining every temporary stream.
    key = ("reblock_fp32", slot)
    owner = (device, stream, get_ident())
    entry = cache.get(key)
    size = math.prod(shape)
    if entry is None or entry[0] != owner or entry[1].numel() < size:
        # Warm-up may use inference_mode and later calls only no_grad.
        with torch.inference_mode(False):
            buffer = torch.empty(shape, device=device, dtype=torch.float32)
        cache[key] = (owner, buffer)
    else:
        buffer = entry[1]
    if buffer.shape == shape:
        return buffer
    return buffer.view(-1)[:size].view(shape)


def fp32_bmm(left: torch.Tensor, right: torch.Tensor, *, slot: str | None = None,
             out: torch.Tensor | None = None) -> torch.Tensor:
    """Multiply FP32 inputs without autocast. Only transient results may use a slot."""
    # The general Hilbert estimator also accepts [N,D] and [...,N,D].
    multiply = torch.bmm if left.ndim == 3 else torch.matmul
    if torch.is_grad_enabled() and (left.requires_grad or right.requires_grad):
        # PyTorch out= operators do not support autograd.
        with torch.autocast(device_type=left.device.type, enabled=False):
            return multiply(left, right)
    if out is None:
        shape = (*left.shape[:-1], right.shape[-1])
        out = (fp32_scratch(left, shape, slot) if slot is not None else
               torch.empty(shape, device=left.device, dtype=torch.float32))
    return multiply(left, right, out=out)
