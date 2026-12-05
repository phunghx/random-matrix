import numpy as np
import pytest

from src.horn_sampling import sample_observed_family


@pytest.mark.parametrize("family", ["gue", "goe", "bernoulli", "uniform_spec"])
def test_noise_family_variance_and_shape(family):
    # Zero signal => observed is pure noise of the given family. Check it is sorted,
    # right length, and has ~target spectral variance (1.0) within tolerance.
    n = 300
    lam = np.zeros(n)
    nu = sample_observed_family(lam, var=1.0, family=family, device="cpu", seed=0)
    assert nu.shape == (n,)
    assert np.all(np.diff(nu) <= 1e-9)
    assert abs(nu.var() - 1.0) < 0.2


def test_uniform_spec_is_not_semicircle():
    # The uniform-spectrum family must differ in shape from a semicircle: its support
    # edge (sqrt(3)~1.73) is well inside the semicircle edge (2.0) for var=1.
    n = 400
    nu = sample_observed_family(np.zeros(n), var=1.0, family="uniform_spec",
                                device="cpu", seed=1)
    assert nu.max() < 1.9
