import pytest
import torch

from src.horn_sampling import forward_map


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_vram_stable_across_batches():
    import numpy as np
    lam = np.linspace(3, -3, 128)
    dev = "cuda:0"
    # warm up to allocate caching allocator pools
    forward_map(lam, var_mu=1.0, n_samples=64, device=dev, seed=0)
    torch.cuda.synchronize(dev)
    base = torch.cuda.memory_reserved(dev)
    for i in range(20):
        forward_map(lam, var_mu=1.0, n_samples=64, device=dev, seed=i)
    torch.cuda.synchronize(dev)
    after = torch.cuda.memory_reserved(dev)
    # reserved memory must not grow across repeated batches (no leak)
    assert after <= base * 1.05


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_vram_stable_large_n():
    # Adaptive chunking must keep reserved memory flat at large n (n=1024) too.
    import numpy as np
    lam = np.linspace(3, -3, 1024)
    dev = "cuda:0"
    forward_map(lam, var_mu=1.0, n_samples=64, device=dev, seed=0)
    torch.cuda.synchronize(dev)
    base = torch.cuda.memory_reserved(dev)
    for i in range(6):
        forward_map(lam, var_mu=1.0, n_samples=64, device=dev, seed=i)
    torch.cuda.synchronize(dev)
    after = torch.cuda.memory_reserved(dev)
    assert after <= base * 1.05
