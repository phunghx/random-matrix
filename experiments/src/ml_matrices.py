"""Real ML matrices for E2. We only need signal *spectra*: GUE/unitarily-invariant
additive noise depends on the signal solely through its eigenvalues, so denoising a real
ML matrix S + N reduces (in law) to deconvolving spec(S). E2c (minibatch noise) is the
exception -- there the noise is not unitarily invariant and we work with the matrices.

Real data: MNIST loaded offline from a local copy.
"""
import os

import numpy as np
import torch

MNIST_ROOT = os.environ.get("MNIST_ROOT", os.path.expanduser("~/datasets"))
CIFAR_ROOT = os.environ.get("CIFAR_ROOT", os.path.expanduser("~/datasets"))


def _raw_data_labels(dataset):
    """Flattened uint8 feature matrix (N x d) and integer labels for a dataset, offline."""
    from torchvision import datasets
    if dataset == "mnist":
        ds = datasets.MNIST(root=MNIST_ROOT, train=True, download=False)
        data = ds.data.reshape(len(ds.data), -1)                 # (N, 784) uint8 tensor
        labels = ds.targets
    elif dataset == "cifar10":
        ds = datasets.CIFAR10(root=CIFAR_ROOT, train=True, download=False)
        data = torch.as_tensor(ds.data).reshape(len(ds.data), -1)  # (N, 3072) uint8
        labels = torch.as_tensor(ds.targets)
    else:
        raise ValueError(f"unknown dataset: {dataset}")
    return data, labels


def _features(n, seed, dataset="mnist"):
    """n standardized flattened feature vectors (n x d), float64, mean-centered."""
    data, _ = _raw_data_labels(dataset)
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(data), size=n, replace=False)
    x = data[idx].to(torch.float64) / 255.0
    x = x - x.mean(0, keepdim=True)
    return x


def _mnist_features(n, seed, root=MNIST_ROOT):
    """Back-compat shim: n standardized MNIST feature vectors (n x 784)."""
    return _features(n, seed, dataset="mnist")


def _normalize_spectrum(ev):
    """Center and scale eigenvalues to variance 1 (so noise var_mu == 1/SNR)."""
    ev = np.sort(np.asarray(ev, dtype=float))[::-1].copy()
    ev = ev - ev.mean()
    s = ev.std()
    return ev / s if s > 0 else ev


def kernel_gram_spectrum(n, kind="linear", seed=0, dataset="mnist"):
    """Spectrum (sorted desc, variance-normalized) of a clean kernel Gram matrix from
    `dataset` features (mnist or cifar10)."""
    x = _features(n, seed, dataset=dataset)
    if kind == "linear":
        g = (x @ x.T) / x.shape[1]
    elif kind == "rbf":
        sq = torch.cdist(x, x) ** 2
        ell2 = torch.median(sq[sq > 0])              # median heuristic
        g = torch.exp(-sq / (2.0 * ell2))
    else:
        raise ValueError(kind)
    ev = torch.linalg.eigvalsh(g).cpu().numpy()
    return _normalize_spectrum(ev)


def _normalize_matrix(g):
    """Center/scale a symmetric matrix so its spectrum has mean 0 and variance 1
    (matches _normalize_spectrum applied to the eigenvalues)."""
    g = np.asarray(g, dtype=float)
    n = g.shape[0]
    ev = np.linalg.eigvalsh(g)
    s = ev.std()
    g = (g - ev.mean() * np.eye(n)) / (s if s > 0 else 1.0)
    return 0.5 * (g + g.T)                            # enforce exact symmetry


def kernel_gram_matrix(n, kind="linear", seed=0, dataset="mnist"):
    """Variance-normalized kernel Gram *matrix* (n x n) from `dataset` features. Its
    spectrum equals kernel_gram_spectrum(...); used where organic noise acts on the matrix."""
    x = _features(n, seed, dataset=dataset)
    if kind == "linear":
        g = (x @ x.T) / x.shape[1]
    elif kind == "rbf":
        sq = torch.cdist(x, x) ** 2
        ell2 = torch.median(sq[sq > 0])              # median heuristic
        g = torch.exp(-sq / (2.0 * ell2))
    else:
        raise ValueError(kind)
    return _normalize_matrix(g.cpu().numpy())


def weight_gram_matrix(hidden=256, epochs=2, seed=0, dataset="mnist"):
    """Variance-normalized first-layer weight Gram *matrix* (hidden x hidden). Its spectrum
    equals weight_gram_spectrum(...)."""
    return _normalize_matrix(_weight_gram(hidden, epochs, seed, dataset))


def _weight_gram(hidden, epochs, seed, dataset):
    """Train a small MLP on `dataset`; return the (unnormalized) first-layer weight Gram."""
    torch.manual_seed(seed)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    data, labels = _raw_data_labels(dataset)
    X = (data.float() / 255.0).to(dev)
    Y = labels.to(dev)
    in_dim = X.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(in_dim, hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, 10)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = torch.nn.CrossEntropyLoss()
    bs = 256
    for _ in range(epochs):
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), bs):
            j = perm[i:i + bs]
            opt.zero_grad()
            lossf(net(X[j]), Y[j]).backward()
            opt.step()
    W1 = net[0].weight.detach().to(torch.float64)           # hidden x in_dim
    g = (W1 @ W1.T).cpu().numpy()
    del X, Y, net, W1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return g


def weight_gram_spectrum(hidden=256, epochs=2, seed=0, dataset="mnist"):
    """Train a small MLP on `dataset` (mnist or cifar10); return the variance-normalized
    spectrum of the first-layer weight Gram W1 W1^T (hidden x hidden)."""
    torch.manual_seed(seed)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    data, labels = _raw_data_labels(dataset)
    X = (data.float() / 255.0).to(dev)
    Y = labels.to(dev)
    in_dim = X.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(in_dim, hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, 10)).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = torch.nn.CrossEntropyLoss()
    bs = 256
    for _ in range(epochs):
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), bs):
            j = perm[i:i + bs]
            opt.zero_grad()
            lossf(net(X[j]), Y[j]).backward()
            opt.step()
    W1 = net[0].weight.detach().to(torch.float64)           # hidden x 784
    g = (W1 @ W1.T).cpu()
    ev = torch.linalg.eigvalsh(g).numpy()
    del X, Y, net, W1, g
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return _normalize_spectrum(ev)


def penultimate_features(hidden=256, epochs=2, n_full=10000, seed=0, root=MNIST_ROOT):
    """Train a small MLP on MNIST; return penultimate-layer features Phi (n_full x hidden)
    as a float64 numpy array. Used for E2c (GGN/feature-Gram minibatch noise)."""
    from torchvision import datasets
    torch.manual_seed(seed)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    ds = datasets.MNIST(root=root, train=True, download=False)
    X = (ds.data.reshape(len(ds.data), -1).float() / 255.0).to(dev)
    Y = ds.targets.to(dev)
    lin1 = torch.nn.Linear(784, hidden).to(dev)
    relu = torch.nn.ReLU()
    head = torch.nn.Linear(hidden, 10).to(dev)
    opt = torch.optim.Adam(list(lin1.parameters()) + list(head.parameters()), lr=1e-3)
    lossf = torch.nn.CrossEntropyLoss()
    bs = 256
    for _ in range(epochs):
        perm = torch.randperm(len(X), device=dev)
        for i in range(0, len(X), bs):
            j = perm[i:i + bs]
            opt.zero_grad()
            lossf(head(relu(lin1(X[j]))), Y[j]).backward()
            opt.step()
    rng = np.random.RandomState(seed)
    idx = torch.as_tensor(rng.choice(len(X), size=n_full, replace=False), device=dev)
    with torch.no_grad():
        phi = relu(lin1(X[idx])).to(torch.float64).cpu().numpy()
    del X, Y, lin1, head
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return phi
