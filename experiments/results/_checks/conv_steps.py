"""Step count and final residual of the 'converged' Phi_inf iteration in phi_inf_conv10
(the run computed them but did not save them). Reproduces the stored W1 as a check."""
import json, sys, os
from multiprocessing import Pool
sys.path.insert(0, os.path.expanduser('~/rm-fix/experiments'))
import numpy as np, torch
from src.signals import planted_spectrum
from src.horn_sampling import sample_observed
from src.phi_inf_iteration import phi_inf_deconv
from src.metrics import wasserstein1_sorted

def cell(a):
    sig, n, seed = a
    torch.set_num_threads(4)
    rng = np.random.RandomState(1000 * seed + 13)
    lam_true = planted_spectrum(n, sig, rng)
    nu = sample_observed(lam_true, 0.5, device='cpu', seed=7000 + seed)
    lam, info = phi_inf_deconv(nu, 0.5, max_iters=150, alpha=0.7, tol=1e-8)
    h = info['residual_inf']
    return dict(signal=sig, n=n, seed=seed, nsteps=len(h), res_first=h[0], res_last=h[-1],
                res_min=min(h), w1=wasserstein1_sorted(lam, lam_true))

if __name__ == '__main__':
    jobs = [(s, n, k) for s in ['twobump', 'lowrank'] for n in [256, 512] for k in range(10)]
    with Pool(10) as p:
        out = p.map(cell, jobs)
    json.dump(out, open(os.path.expanduser('~/conv_steps.json'), 'w'), indent=1)
    print('done', len(out))
