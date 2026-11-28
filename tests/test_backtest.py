import numpy as np
import pandas as pd

from riskengine.backtest import exceedances, kupiec_test


def test_exceedances_are_aligned_by_date():
    idx = pd.date_range("2024-01-01", periods=4)
    loss = pd.Series([1.0, 5.0, 2.0, 9.0], index=idx)
    var = pd.Series([3.0, 3.0, 3.0], index=idx[1:])  # no forecast for the first day
    exc = exceedances(loss, var)
    assert exc.index.tolist() == idx[1:].tolist()
    assert exc.tolist() == [True, False, True]


def test_kupiec_accepts_correct_rate_and_rejects_double_rate():
    rng = np.random.default_rng(0)
    n, alpha = 5000, 0.99
    good = pd.Series(rng.random(n) < 0.01)
    bad = pd.Series(rng.random(n) < 0.02)
    assert kupiec_test(good, alpha)["p_value_kupiec"] > 0.05
    assert kupiec_test(bad, alpha)["p_value_kupiec"] < 0.01
    assert kupiec_test(bad, alpha)["p_value_binomial"] < 0.01


def test_kupiec_handles_zero_exceedances():
    res = kupiec_test(pd.Series([False] * 1000), 0.99)
    assert res["exceedances"] == 0
    assert 0.0 <= res["p_value_kupiec"] <= 1.0


from riskengine.backtest import acerbi_szekely_z2, basel_traffic_light, christoffersen_test  # noqa: E402


def test_christoffersen_detects_clustering():
    rng = np.random.default_rng(1)
    independent = pd.Series(rng.random(5000) < 0.02)
    clustered = pd.Series(np.zeros(5000, dtype=bool))
    for start in range(0, 5000, 500):          # 10 bursts of 10 consecutive hits
        clustered.iloc[start:start + 10] = True
    assert christoffersen_test(independent)["p_value_independence"] > 0.05
    assert christoffersen_test(clustered)["p_value_independence"] < 0.001


def test_z2_is_zero_for_correct_normal_model():
    from scipy.stats import norm
    rng = np.random.default_rng(2)
    alpha, n = 0.975, 200_000
    loss = pd.Series(rng.standard_normal(n))
    var = norm.ppf(alpha)
    es = norm.pdf(var) / (1 - alpha)
    f = pd.DataFrame({"VaR": var, "ES": es}, index=loss.index)
    assert abs(acerbi_szekely_z2(loss, f, alpha)) < 0.05
    f_low = f / 1.5                            # risk underestimated -> clearly negative Z2
    assert acerbi_szekely_z2(loss, f_low, alpha) < -0.7


def test_basel_zones():
    exc = pd.Series([False] * 1000)
    exc.iloc[900:912] = True                   # 12 hits within the last 250 days -> red
    res = basel_traffic_light(exc)
    assert res["latest_zone"] == "red"
    assert abs(res["share_green"] + res["share_yellow"] + res["share_red"] - 1) < 1e-12
