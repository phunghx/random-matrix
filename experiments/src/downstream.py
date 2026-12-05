"""Downstream pattern-recognition pipelines for the major revision (Reviewer #2).

Two demonstrations that a *corrected spectrum* (kept observed eigenvectors, corrected
eigenvalues) improves an actual pipeline, not just a spectral metric:

1. KRR -- kernel ridge regression on MNIST digits. The Gram matrix C = S + N is
   denoised to Xi = U diag(lam_hat) U^T (U from C's eigendecomposition), and KRR is run
   with K = Xi + gamma I. Test accuracy on held-out digits scores the pipeline.

2. LDA -- linear discriminant analysis (shared-covariance Mahalanobis scoring), on a
   non-image tabular dataset (UCI Wisconsin breast cancer). The population-covariance proxy is
   observed through low-precision quantization (organic additive noise, known floor,
   as in the main paper's organic-noise section); the deconvolved covariance Xi_m = U
   diag(lam_hat_m) U^T replaces the quantized one in the Mahalanobis scoring.

Both pipelines use the SAME observed object for every method (fair comparison), and the
oracle (clean S / unquantized covariance) is included as a reference upper bound.
"""
import numpy as np


def cleaned_matrix(evals_asc, evecs, lam_hat):
    """Xi = U diag(lam) U^T pairing corrected eigenvalues with C's eigenvectors.
    `evals_asc` ascending (as from eigh), `evecs` columns matching, `lam_hat` in any
    order (aligned by ranking)."""
    # evecs[:, i] carries evals_asc[i] (ascending), so the i-th smallest corrected
    # value pairs with the i-th eigenvector. Sorting lam_hat ascending is the
    # order-invariant alignment.
    lam_aligned = np.sort(np.asarray(lam_hat, dtype=float))
    return (evecs * lam_aligned) @ evecs.T


def _kvec_rows(xa, xb, kind, ell2):
    """Kernel matrix rows of xb against xa; features assumed mean-centered."""
    if kind == "linear":
        return xb @ xa.T / xa.shape[1]
    sq = np.sum((xb[:, None, :] - xa[None, :, :]) ** 2, axis=2)
    return np.exp(-sq / (2.0 * ell2))


def krr_solve(Ktr_clean, ytr, gamma):
    """Solve (K + gamma I) w = y."""
    n = Ktr_clean.shape[0]
    return np.linalg.solve(Ktr_clean + gamma * np.eye(n), ytr)


def krr_fit_predict(xtr, xte, ytr, yte, Ktr_clean, gamma, kind="rbf", ell2=None,
                    n_classes=None):
    """Multiclass KRR (one-hot labels 0..C-1): fit on (xtr, ytr) with denoised
    training Gram Ktr_clean; score test accuracy on (xte, yte). Works for C=2 (the
    synthetic test) and C=10 (MNIST)."""
    ytr = np.asarray(ytr).astype(int)
    if n_classes is None:
        n_classes = int(ytr.max()) + 1
    Y = np.eye(n_classes)[ytr]
    w = krr_solve(Ktr_clean, Y, gamma)          # (n_tr, C)
    kvec = _kvec_rows(xtr, xte, kind, ell2)      # (n_te, n_tr)
    scores = kvec @ w                            # (n_te, C)
    pred = np.argmax(scores, axis=1)
    return float(np.mean(pred == np.asarray(yte).astype(int)))


def krr_cv_gamma(xtr, ytr, Ktr_clean, kind="rbf", ell2=None, gammas=None, nfolds=4,
                 n_classes=None):
    """Choose gamma by K-fold CV on the training points (each method tunes its own).
    Multiclass one-hot, same convention as krr_fit_predict."""
    if gammas is None:
        gammas = np.logspace(-3, 2, 16)
    ytr = np.asarray(ytr).astype(int)
    if n_classes is None:
        n_classes = int(ytr.max()) + 1
    Y = np.eye(n_classes)[ytr]
    perm = np.random.RandomState(0).permutation(len(ytr))
    folds = np.array_split(perm, nfolds)
    best_g, best_acc = float(gammas[0]), -1.0
    for g in gammas:
        accs = []
        for i in range(nfolds):
            va = folds[i]
            tr = np.concatenate([folds[j] for j in range(nfolds) if j != i])
            Kva = _kvec_rows(xtr[tr], xtr[va], kind, ell2)
            w = krr_solve(Ktr_clean[tr][:, tr], Y[tr], g)
            scores = Kva @ w
            accs.append(float(np.mean(np.argmax(scores, axis=1) == ytr[va])))
        m = float(np.mean(accs))
        if m > best_acc:
            best_acc, best_g = m, float(g)
    return best_g, best_acc


def lda_accuracy(xtr, ytr, xte, yte, cov, ridge=1e-3):
    """LDA: Mahalanobis nearest-class-mean scoring with a SHARED covariance `cov` and class
    means from the training data (with one shared covariance the quadratic terms cancel,
    so the rule is linear). Returns test accuracy. The deconvolved
    covariance may be slightly indefinite, so Cholesky gets an adaptive ridge and a
    pseudo-inverse fallback."""
    cov = np.asarray(cov, dtype=float)
    cov = 0.5 * (cov + cov.T)
    n = cov.shape[0]
    L = None
    for k in range(6):
        try:
            L = np.linalg.cholesky(cov + ridge * (10.0 ** k) * np.eye(n))
            break
        except np.linalg.LinAlgError:
            continue
    if L is None:
        eigv, evec = np.linalg.eigh(cov)
        keep = eigv > 1e-8 * max(float(eigv.max()), 1.0)
        Linv = (evec[:, keep] / np.sqrt(eigv[keep])).T
    else:
        Linv = _solve_tri(L, np.eye(n))
    classes = np.unique(ytr)
    means = [xtr[ytr == c].mean(0) for c in classes]
    scores = np.stack([
        -0.5 * np.sum(((xte - m) @ Linv.T) ** 2, axis=1) for m in means
    ], axis=1)
    pred = classes[np.argmax(scores, axis=1)]
    return float(np.mean(pred == np.asarray(yte)))


def _solve_tri(L, B):
    """Solve L X = B for lower-triangular L (forward substitution, no scipy)."""
    X = np.zeros_like(B)
    for i in range(L.shape[0]):
        X[i] = (B[i] - L[i, :i] @ X[:i]) / L[i, i]
    return X


def _deconv_methods(evc, var_mu, hcfg, device, seed):
    """naive / free / phi8 / hive8 spectra from an observed spectrum (evc ascending).
    phi8 is the same damped iteration run against the n->infinity map (Reviewer #4's
    control)."""
    from src.free_deconv import free_additive_deconv
    from src.deconv import hive_deconv
    from src.phi_inf_iteration import phi_inf_deconv
    lam_phi, _ = phi_inf_deconv(evc, var_mu, n_iters=hcfg["n_iters"], alpha=hcfg["alpha"])
    lam_hive, _ = hive_deconv(evc, var_mu, n_iters=hcfg["n_iters"], alpha=hcfg["alpha"],
                              n_samples=hcfg["n_samples"], device=device, seed=seed)
    return {"naive": evc.copy(),
            "free": free_additive_deconv(evc, var_mu),
            "phi8": lam_phi,
            "hive8": lam_hive}


def krr_demo(x_tr, x_te, y_tr, y_te, bits, hcfg, device, seed, gammas=None):
    """KRR on kernel features under organic quantization noise (the MNIST demo).

    The clean training Gram G is variance-normalized (eigenvalue std 1), quantized to
    `bits` with stochastic rounding (organic additive noise, known floor
    var_mu = n*delta^2/6), eigendecomposed C = U diag(nu) U^T, and each method
    reconstructs the Gram as Xi = U diag(lam_hat) U^T. KRR is fit on the reconstructed
    Gram (gamma by K-fold CV on that same Gram; each method tunes its own) and scored
    on the test features with the true (normalized) feature kernel. The oracle uses the
    clean Gram directly. Returns {method: test accuracy}.
    """
    from src.quantize import stochastic_quantize, quantization_var_mu
    n = x_tr.shape[0]
    G_raw = x_tr @ x_tr.T
    diag_mean = float(np.trace(G_raw) / n)
    ev_clean = np.linalg.eigvalsh(G_raw)
    s = float(ev_clean.std())
    G = (G_raw - diag_mean * np.eye(n)) / s
    rng = np.random.RandomState(100 * seed + 21)
    C, delta = stochastic_quantize(G, bits, rng)
    var_mu = quantization_var_mu(delta, n)
    evc, U = np.linalg.eigh(C)                       # ascending
    kernels = {}
    for m, lam in _deconv_methods(evc, var_mu, hcfg, device,
                                  seed=9000 + seed).items():
        kernels[m] = cleaned_matrix(evc, U, lam)
    kernels["oracle"] = G
    # normalized-scale test kernel: off-diagonals of (G_raw - diag_mean I)/s are
    # (x_i . x_j)/s, so k_norm(x_te, x_tr_j) = (x_te @ x_tr.T)/s.
    kvec_te = (x_te @ x_tr.T) / s
    if gammas is None:
        gammas = np.logspace(-4, 1, 12)
    ytr = np.asarray(y_tr).astype(int)
    ncl = int(ytr.max()) + 1
    Y = np.eye(ncl)[ytr]
    perm = np.random.RandomState(0).permutation(n)
    folds = np.array_split(perm, 4)
    out = {}
    for m, Kc in kernels.items():
        best_g, best_acc = float(gammas[0]), -1.0
        for g in gammas:
            accs = []
            for i in range(4):
                va = folds[i]
                tr = np.concatenate([folds[j] for j in range(4) if j != i])
                w = krr_solve(Kc[tr][:, tr], Y[tr], g)
                scores = Kc[va][:, tr] @ w               # rows = validation, cols = train
                accs.append(float(np.mean(np.argmax(scores, axis=1) == ytr[va])))
            acc = float(np.mean(accs))
            if acc > best_acc:
                best_acc, best_g = acc, float(g)
        w = krr_solve(Kc, Y, best_g)
        scores = kvec_te @ w
        out[m] = float(np.mean(np.argmax(scores, axis=1) == np.asarray(y_te).astype(int)))
    return out


def lda_demo(x_tr, y_tr, x_te, y_te, bits, hcfg, device, seed):
    """Shared-covariance Mahalanobis (LDA) under organic quantization (the WDBC demo).

    The training covariance is quantized to `bits` (stochastic rounding, known floor),
    eigendecomposed, and each method's deconvolved covariance Xi = U diag(lam_hat) U^T
    replaces the quantized one in the scoring. The oracle uses the clean covariance.
    Returns {method: test accuracy}.
    """
    from src.quantize import stochastic_quantize, quantization_var_mu
    Sigma = np.cov(x_tr.T)
    rng = np.random.RandomState(100 * seed + 23)
    C, delta = stochastic_quantize(Sigma, bits, rng)
    var_mu = quantization_var_mu(delta, Sigma.shape[0])
    evc, U = np.linalg.eigh(C)                       # ascending
    out = {}
    for m, lam in _deconv_methods(evc, var_mu, hcfg, device,
                                  seed=9000 + seed).items():
        out[m] = lda_accuracy(x_tr, y_tr, x_te, y_te, cleaned_matrix(evc, U, lam))
    out["oracle"] = lda_accuracy(x_tr, y_tr, x_te, y_te, Sigma)
    return out
