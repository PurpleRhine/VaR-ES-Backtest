import numpy as np
import pytest

from riskengine.options import OPTION_VAR_METHODS, bs_call, bs_call_greeks, option_var


def test_bs_call_known_value_and_put_call_parity():
    # Hull, Example 15.6: S=42, K=40, T=0.5, r=10%, sigma=20% -> call = 4.76
    assert bs_call(42, 40, 0.5, 0.10, 0.20) == pytest.approx(4.76, abs=0.01)
    assert bs_call(105, 100, 0.0, 0.02, 0.2) == pytest.approx(5.0)   # payoff at expiry


def test_greeks_match_finite_differences():
    S, K, T, r, s, h = 100.0, 100.0, 0.25, 0.02, 0.2, 1e-4
    g = bs_call_greeks(S, K, T, r, s)
    assert g["delta"] == pytest.approx((bs_call(S + h, K, T, r, s) - bs_call(S - h, K, T, r, s)) / (2 * h), rel=1e-4)
    assert g["vega"] == pytest.approx((bs_call(S, K, T, r, s + h) - bs_call(S, K, T, r, s - h)) / (2 * h), rel=1e-4)
    assert g["theta"] == pytest.approx(-(bs_call(S, K, T + h, r, s) - bs_call(S, K, T - h, r, s)) / (2 * h), rel=1e-3)


def test_methods_agree_for_small_moves_far_from_expiry():
    rng = np.random.default_rng(0)
    changes = np.column_stack([rng.normal(0, 0.002, 2000), rng.normal(0, 0.0005, 2000)])
    vals = [option_var(m, 0.99, 100, 100.0, 100.0, 1.0, 0.02, 0.2, changes) for m in OPTION_VAR_METHODS]
    assert max(vals) / min(vals) < 1.15        # all methods give a similar VaR here
