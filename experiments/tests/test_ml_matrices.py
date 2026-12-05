import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
import os
from src.ml_matrices import kernel_gram_spectrum, MNIST_ROOT, CIFAR_ROOT

pytestmark = pytest.mark.skipif(
    not os.path.isdir(os.path.join(MNIST_ROOT, "MNIST")),
    reason="offline MNIST not present")

_CIFAR_OK = os.path.isdir(os.path.join(CIFAR_ROOT, "cifar-10-batches-py"))


@pytest.mark.parametrize("kind", ["linear", "rbf"])
def test_kernel_spectrum_normalized(kind):
    ev = kernel_gram_spectrum(128, kind=kind, seed=0)
    assert ev.shape == (128,)
    assert np.all(np.diff(ev) <= 1e-9)            # sorted descending
    assert abs(ev.mean()) < 1e-9                  # centered
    assert abs(ev.std() - 1.0) < 1e-6             # variance-normalized


def test_kernel_spectrum_is_structured():
    # Real kernel spectra are heavy-tailed: top eigenvalue >> bulk (not semicircle-like).
    ev = kernel_gram_spectrum(256, kind="linear", seed=1)
    assert ev[0] > 3.0   # in units of std


@pytest.mark.skipif(not _CIFAR_OK, reason="offline CIFAR-10 not present")
@pytest.mark.parametrize("kind", ["linear", "rbf"])
def test_cifar_kernel_spectrum_normalized(kind):
    ev = kernel_gram_spectrum(128, kind=kind, seed=0, dataset="cifar10")
    assert ev.shape == (128,)
    assert np.all(np.diff(ev) <= 1e-9)            # sorted descending
    assert abs(ev.mean()) < 1e-9                  # centered
    assert abs(ev.std() - 1.0) < 1e-6             # variance-normalized


@pytest.mark.skipif(not _CIFAR_OK, reason="offline CIFAR-10 not present")
def test_cifar_kernel_spectrum_is_structured():
    ev = kernel_gram_spectrum(256, kind="linear", seed=1, dataset="cifar10")
    assert ev[0] > 3.0
