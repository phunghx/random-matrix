"""GPU selection and leak-safe helpers. Project constraint: use at most 6 GPUs."""
import os
import torch

MAX_GPUS = 6  # user constraint: 6 GPUs only (8 are present on this machine)


def available_devices():
    """Return up to MAX_GPUS CUDA device strings, or ['cpu'] if no CUDA."""
    if not torch.cuda.is_available():
        return ["cpu"]
    n = min(torch.cuda.device_count(), MAX_GPUS)
    return [f"cuda:{i}" for i in range(n)]


def pin_visible_devices():
    """Restrict CUDA_VISIBLE_DEVICES to the first MAX_GPUS devices.

    Call this in a worker process *before* any CUDA context is created.
    """
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(MAX_GPUS))


def free(*tensors):
    """Explicitly drop tensor references and clear the CUDA caching allocator.

    Used per-batch to keep reserved VRAM flat across long runs (no leak)."""
    for t in tensors:
        del t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
