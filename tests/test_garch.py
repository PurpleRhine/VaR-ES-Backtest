import numpy as np
import pandas as pd
import pytest

from riskengine.garch import fit_garch, garch_variance, rolling_garch


def _simulate_garch(n=4000, omega=2e-6, a=0.08, b=0.90, nu=None, seed=3):
    """Simulate a GARCH(1,1) path with known parameters."""
    rng = np.random.default_rng(seed)
    if nu is None:
        z = rng.standard_normal(n)
    else:
        z = rng.standard_t(nu, n) * np.sqrt((nu - 2) / nu)  # variance 1
    eps = np.empty(n)
    s2 = omega / (1 - a - b)
    for i in range(n):
        eps[i] = np.sqrt(s2) * z[i]
        s2 = omega + a * eps[i] ** 2 + b * s2
    return eps


def test_fit_recovers_parameters():
    p = fit_garch(_simulate_garch(), "normal")
    assert p.a == pytest.approx(0.08, abs=0.03)
    assert p.b == pytest.approx(0.90, abs=0.04)
    assert p.persistence < 1


def test_fit_t_finds_fat_tails():
    p = fit_garch(_simulate_garch(nu=5, seed=4), "t")
    assert 3 < p.nu < 9


def test_variance_recursion():
    s2 = garch_variance(np.array([0.1, -0.2, 0.0]), omega=0.01, a=0.1, b=0.5, sigma2_0=0.04)
    assert s2[1] == pytest.approx(0.01 + 0.1 * 0.01 + 0.5 * 0.04)
    assert s2[2] == pytest.approx(0.01 + 0.1 * 0.04 + 0.5 * s2[1])


def test_rolling_garch_has_no_look_ahead():
    r = pd.Series(_simulate_garch(n=1300), index=pd.bdate_range("2000-01-03", periods=1300))
    k = 1150
    shocked = r.copy()
    shocked.iloc[k] = -0.3
    f0 = rolling_garch(r, window=1000, refit_every=50).forecast
    f1 = rolling_garch(shocked, window=1000, refit_every=50).forecast
    until_k = f0.index <= r.index[k]
    pd.testing.assert_frame_equal(f0[until_k], f1[until_k])
    assert f1.loc[r.index[k + 1], "sigma"] > f0.loc[r.index[k + 1], "sigma"]
